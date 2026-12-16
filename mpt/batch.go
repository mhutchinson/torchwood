// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mpt

import (
	"encoding/binary"
	"slices"
)

// SetBatch adds or updates the given pre-sorted key-value pairs in the in-memory tree.
func (t *memTree) SetBatch(changes []KeyVal) error {
	if t.err != nil {
		return t.err
	}
	if err := checkBatch(changes); err != nil {
		return err
	}
	for _, kv := range changes {
		if err := t.Set(kv.Key, kv.Val); err != nil {
			return err
		}
	}
	return nil
}

// SetBatch adds or updates the given pre-sorted key-value pairs in the on-disk tree.
//
// Unlike calling [diskTree.Set] in a loop, which walks from the root and recomputes
// and journals O(depth) inner hashes per key, SetBatch walks the modified trie
// frontier once over the sorted batch, hashing new leaves from memory and updating
// each modified inner node once bottom-up.
func (t *diskTree) SetBatch(changes []KeyVal) error {
	t.mmu.RLock()
	defer t.mmu.RUnlock()

	if t.err != nil {
		return t.err
	}
	if err := checkBatch(changes); err != nil {
		return err
	}
	if len(changes) == 0 {
		return nil
	}

	if t.hdr().exact() {
		if err := t.hdr().setExact(t, false); err != nil {
			return err
		}
		if err := t.pmem.Sync(); err != nil {
			return t.broken(err)
		}
	}

	oldRoot := t.hdr().root()
	if oldRoot.isNil() {
		res, err := t.mergeAround(changes, nil, nil)
		if err != nil {
			return err
		}
		// Set dirty and root together inside a group so a crash during a
		// multi-frame cold build never leaves dirty=true with root=0.
		if err := t.pmem.BeginGroup(); err != nil {
			return t.broken(err)
		}
		if !t.hdr().dirty() {
			if err := t.hdr().setDirty(t, true); err != nil {
				t.pmem.EndGroup()
				return err
			}
		}
		if err := t.setAddrAt(hdrRoot, addr(res.ptr)); err != nil {
			t.pmem.EndGroup()
			return err
		}
		if err := t.pmem.EndGroup(); err != nil {
			return t.broken(err)
		}
		_ = t.check // t.check()
		return nil
	}

	if !t.hdr().dirty() {
		if err := t.hdr().setDirty(t, true); err != nil {
			return err
		}
	}
	newRoot, _, err := t.setBatchSubtree(oldRoot, -1, changes, nil)
	if err != nil {
		return err
	}
	if newRoot != oldRoot {
		if err := t.setAddrAt(hdrRoot, addr(newRoot)); err != nil {
			return err
		}
	}
	_ = t.check // t.check()
	return nil
}

// writeCleanNode writes bit, left, right, ihash, and dirty=0 to node n in one mutation.
func (t *diskTree) writeCleanNode(n *diskNode, bit int, left, right ptr, h Hash) error {
	var buf [nodeSize]byte
	binary.BigEndian.PutUint16(buf[nodeBitDirty:], uint16(bit)<<1) // dirty=0
	putPtr(buf[nodeLeft:], left)
	putPtr(buf[nodeRight:], right)
	copy(buf[nodeIHash:], h[:])
	return t.mutate(n[:], buf[:])
}

// newCleanSplit allocates and initializes a clean inner node splitting at bit
// between left and right with precomputed inner hash h.
func (t *diskTree) newCleanSplit(bit int, left, right ptr, h Hash) (ptr, error) {
	n, err := t.newNode()
	if err != nil {
		return 0, err
	}
	if err := t.writeCleanNode(n, bit, left, right, h); err != nil {
		return 0, err
	}
	return nodePtr(t.addr(n)), nil
}

// probedLeaf caches the single leaf read along an in-memory lookup spine so
// every ancestor along that spine learns its subtree prefix without extra I/O.
// Value decoding is deferred until needed so torn values from a prior crash
// can be overwritten during recovery without failing the probe.
type probedLeaf struct {
	ptr ptr
	buf []byte
	key Key
}

func decodeLeafVal(buf []byte, keyLen int) (Val, bool) {
	_, kvn := binary.Uvarint(buf[2:])
	i := 2 + kvn + keyLen
	vn, vvn := binary.Uvarint(buf[i:])
	if vvn <= 0 || vn > uint64(len(buf)-i-vvn) {
		return nil, false
	}
	i += vvn
	return buf[i : i+int(vn)], true
}

func (t *diskTree) probeSubtree(p ptr, pbit int, targetKey Key) (probedLeaf, error) {
	for !p.isLeaf() {
		n, err := t.node(p.addr())
		if err != nil {
			return probedLeaf{}, err
		}
		nbit := n.bit()
		if nbit <= pbit {
			return probedLeaf{}, t.broken(errCorrupt)
		}
		pbit = nbit
		if targetKey.bit(nbit) == 0 {
			p = n.left()
		} else {
			p = n.right()
		}
	}
	buf, key, _, err := loadLeaf(t, int64(p.addr()), false)
	if err != nil {
		return probedLeaf{}, err
	}
	return probedLeaf{ptr: p, buf: buf, key: key}, nil
}

func (t *diskTree) setBatchSubtree(p ptr, pbit int, batch []KeyVal, probed *probedLeaf) (ptr, Hash, error) {
	if p.isNil() {
		return 0, Hash{}, t.broken(errCorrupt)
	}
	if probed == nil {
		pl, err := t.probeSubtree(p, pbit, batch[0].Key)
		if err != nil {
			return 0, Hash{}, err
		}
		probed = &pl
	}

	var before, inside, after []KeyVal
	var mid batchItem

	if p.isLeaf() {
		if probed.ptr != p {
			return 0, Hash{}, t.broken(errCorrupt)
		}
		pkey := prefix(probed.key, maxKeyBits)
		before, inside, after = partitionByPrefix(batch, pkey)

		var val Val
		leafP := p
		if len(inside) == 1 {
			val = inside[0].Val
			newAddr, err := t.setLeafVal(p.addr(), val)
			if err != nil {
				return 0, Hash{}, err
			}
			leafP = leafPtr(newAddr)
		} else {
			var ok bool
			val, ok = decodeLeafVal(probed.buf, len(probed.key))
			if !ok {
				return 0, Hash{}, t.broken(errCorrupt)
			}
		}
		mid = batchItem{
			key:  pkey,
			hash: hashLeaf(probed.key, val),
			ptr:  leafP,
		}
	} else {
		n, err := t.node(p.addr())
		if err != nil {
			return 0, Hash{}, err
		}
		nbit := n.bit()
		if nbit <= pbit {
			return 0, Hash{}, t.broken(errCorrupt)
		}
		pkey := prefix(probed.key, nbit)
		before, inside, after = partitionByPrefix(batch, pkey)

		if len(inside) == 0 {
			h, err := t.rehashAt(p, pbit, false)
			if err != nil {
				return 0, Hash{}, err
			}
			mid = batchItem{key: pkey, hash: h, ptr: p}
		} else {
			// Mark n dirty before mutating descendants so any intermediate
			// pmem state flushed prior to unwind remains hash-consistent.
			if !n.dirty() {
				if err := n.setDirty(t, true); err != nil {
					return 0, Hash{}, err
				}
			}
			inLeft, inRight := splitAtBit(inside, nbit)
			var lp, rp *probedLeaf
			if probed.key.bit(nbit) == 0 {
				lp = probed
			} else {
				rp = probed
			}
			origLeft, origRight := n.left(), n.right()

			lPtr, lHash, err := t.updateChild(origLeft, nbit, inLeft, lp)
			if err != nil {
				return 0, Hash{}, err
			}
			rPtr, rHash, err := t.updateChild(origRight, nbit, inRight, rp)
			if err != nil {
				return 0, Hash{}, err
			}

			n, err = t.node(p.addr())
			if err != nil {
				return 0, Hash{}, err
			}
			h := hashInner(nbit, lHash, rHash)
			if err := t.writeCleanNode(n, nbit, lPtr, rPtr, h); err != nil {
				return 0, Hash{}, err
			}
			mid = batchItem{key: pkey, hash: h, ptr: p}
		}
	}

	if len(before) == 0 && len(after) == 0 {
		return mid.ptr, mid.hash, nil
	}
	res, err := t.mergeAround(before, &mid, after)
	if err != nil {
		return 0, Hash{}, err
	}
	return res.ptr, res.hash, nil
}

func (t *diskTree) updateChild(child ptr, pbit int, sub []KeyVal, probed *probedLeaf) (ptr, Hash, error) {
	if len(sub) > 0 {
		return t.setBatchSubtree(child, pbit, sub, probed)
	}
	h, err := t.rehashAt(child, pbit, false)
	return child, h, err
}

// A batchItem represents a complete subtree on the reduction stack during mergeAround.
type batchItem struct {
	key  keyPrefix
	hash Hash
	ptr  ptr
}

// mergeAround folds sorted new keys before, an optional existing/updated
// subtree mid, and sorted new keys after into a single complete subtree.
func (t *diskTree) mergeAround(before []KeyVal, mid *batchItem, after []KeyVal) (batchItem, error) {
	var stackBuf [64]batchItem
	s := stackBuf[:0]

	push := func(it batchItem) error {
		s = append(s, it)
		for len(s) >= 3 && s[len(s)-3].key.overlap(s[len(s)-2].key) > s[len(s)-2].key.overlap(s[len(s)-1].key) {
			m, err := t.mergeBatchItems(s[len(s)-3], s[len(s)-2])
			if err != nil {
				return err
			}
			s[len(s)-3] = m
			s[len(s)-2] = s[len(s)-1]
			s = s[:len(s)-1]
		}
		return nil
	}
	pushLeaves := func(kvs []KeyVal) error {
		for i := range kvs {
			kv := kvs[i]
			lp, err := t.newLeaf(kv.Key, kv.Val)
			if err != nil {
				return err
			}
			if err := push(batchItem{
				key:  prefix(kv.Key, maxKeyBits),
				hash: hashLeaf(kv.Key, kv.Val),
				ptr:  lp,
			}); err != nil {
				return err
			}
		}
		return nil
	}

	if err := pushLeaves(before); err != nil {
		return batchItem{}, err
	}
	if mid != nil {
		if err := push(*mid); err != nil {
			return batchItem{}, err
		}
	}
	if err := pushLeaves(after); err != nil {
		return batchItem{}, err
	}

	for len(s) >= 2 {
		m, err := t.mergeBatchItems(s[len(s)-2], s[len(s)-1])
		if err != nil {
			return batchItem{}, err
		}
		s[len(s)-2] = m
		s = s[:len(s)-1]
	}
	return s[0], nil
}

func (t *diskTree) mergeBatchItems(x, y batchItem) (batchItem, error) {
	b := x.key.overlap(y.key)
	h := hashInner(b, x.hash, y.hash)
	p, err := t.newCleanSplit(b, x.ptr, y.ptr, h)
	if err != nil {
		return batchItem{}, err
	}
	return batchItem{
		key:  x.key.truncate(b),
		hash: h,
		ptr:  p,
	}, nil
}

// partitionByPrefix splits strictly ascending batch into keys < p, == p, and > p.
func partitionByPrefix(batch []KeyVal, p keyPrefix) (before, inside, after []KeyVal) {
	if len(batch) == 0 {
		return nil, nil, nil
	}
	if prefix(batch[0].Key, p.bits).compare(p) == 0 && prefix(batch[len(batch)-1].Key, p.bits).compare(p) == 0 {
		return nil, batch, nil
	}
	inStart, _ := slices.BinarySearchFunc(batch, p, func(kv KeyVal, target keyPrefix) int {
		return prefix(kv.Key, target.bits).compare(target)
	})
	inEndOff, _ := slices.BinarySearchFunc(batch[inStart:], p, func(kv KeyVal, target keyPrefix) int {
		if prefix(kv.Key, target.bits).compare(target) <= 0 {
			return -1
		}
		return 1
	})
	inEnd := inStart + inEndOff
	return batch[:inStart], batch[inStart:inEnd], batch[inEnd:]
}

// splitAtBit splits inside (all sharing bits 0..b-1, sorted by Key.Compare)
// into keys with bit(b) == 0 and keys with bit(b) == 1.
func splitAtBit(inside []KeyVal, b int) (left, right []KeyVal) {
	if len(inside) == 0 || inside[0].Key.bit(b) != 0 {
		return nil, inside
	}
	if inside[len(inside)-1].Key.bit(b) == 0 {
		return inside, nil
	}
	i, _ := slices.BinarySearchFunc(inside, b, func(kv KeyVal, bitIdx int) int {
		return kv.Key.bit(bitIdx) - 1
	})
	return inside[:i], inside[i:]
}
