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
// Unlike calling [diskTree.Set] in a loop—which walks from the root and recomputes
// and journals O(depth) inner hashes per key—SetBatch walks the modified trie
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
	if oldRoot == 0 {
		newRoot, err := t.buildEmptyBatch(changes)
		if err != nil {
			return err
		}
		rootNode, err := t.child(newRoot)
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
		if err := t.hdr().setRoot(t, rootNode); err != nil {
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
		rootNode, err := t.child(newRoot)
		if err != nil {
			return err
		}
		if err := t.hdr().setRoot(t, rootNode); err != nil {
			return err
		}
	}
	_ = t.check // t.check()
	return nil
}

// initClean initializes node n with leaf (key, val), split bit, children,
// precomputed inner hash ihash, and dirty=false in a single mutation.
func (n *diskNode) initClean(t *diskTree, key Key, val Val, bit int, left, right addr, ihash Hash) error {
	leaf := t.pmem.DiskSize()
	if err := appendLeaf(t, key, val); err != nil {
		return err
	}

	var buf [nodeSize]byte
	binary.BigEndian.PutUint16(buf[nodeBitDirty:], uint16(bit)<<1) // dirty=0
	putAddr(buf[nodeLeft:], left)
	putAddr(buf[nodeRight:], right)
	putAddr(buf[nodeLeaf:], addr(leaf))
	copy(buf[nodeIHash:], ihash[:])
	return t.mutate(n[:], buf[:])
}

// buildEmptyBatch constructs a threaded Patricia trie for sorted changes
// (len(changes) >= 1) when the tree is initially empty.
func (t *diskTree) buildEmptyBatch(changes []KeyVal) (addr, error) {
	first := changes[0]
	nilNode, err := t.newNode()
	if err != nil {
		return 0, err
	}
	if err := nilNode.initClean(t, first.Key, first.Val, 0, 0, 0, Hash{}); err != nil {
		return 0, err
	}
	nilAddr := t.addr(nilNode)
	if len(changes) == 1 {
		return nilAddr, nil
	}

	mid := batchItem{
		key:  prefix(first.Key, maxKeyBits),
		hash: hashLeaf(first.Key, first.Val),
		addr: nilAddr,
	}
	res, err := t.mergeAround(nil, mid, changes[1:])
	if err != nil {
		return 0, err
	}
	return res.addr, nil
}

// probedLeaf caches the single leaf read along an in-memory lookup spine so
// every ancestor along that spine learns its subtree prefix without extra I/O.
type probedLeaf struct {
	addr addr
	key  Key
	val  Val
}

func (t *diskTree) probeSubtree(startAddr addr, pbit int, targetKey Key) (probedLeaf, error) {
	curAddr := startAddr
	curPbit := pbit
	for {
		cur, err := t.child(curAddr)
		if err != nil {
			return probedLeaf{}, err
		}
		nbit := cur.bit()
		if nbit <= curPbit {
			key, val, err := cur.keyVal(t)
			if err != nil {
				return probedLeaf{}, err
			}
			return probedLeaf{addr: curAddr, key: key, val: val}, nil
		}
		if targetKey.bit(nbit) == 0 {
			curAddr = cur.left()
		} else {
			curAddr = cur.right()
		}
		curPbit = nbit
	}
}

func (t *diskTree) setBatchSubtree(a addr, pbit int, batch []KeyVal, probed *probedLeaf) (addr, Hash, error) {
	n, err := t.child(a)
	if err != nil {
		return 0, Hash{}, err
	}
	nbit := n.bit()

	if probed == nil {
		pl, err := t.probeSubtree(a, pbit, batch[0].Key)
		if err != nil {
			return 0, Hash{}, err
		}
		probed = &pl
	}

	bits := nbit
	if nbit <= pbit {
		bits = maxKeyBits
	}
	pkey := prefix(probed.key, bits)
	before, inside, after := partitionByPrefix(batch, pkey)

	var mid batchItem
	switch {
	case bits == maxKeyBits:
		// Leaf node: probed must be this exact leaf.
		if probed.addr != a {
			return 0, Hash{}, t.broken(errCorrupt)
		}
		val := probed.val
		if len(inside) == 1 {
			val = inside[0].Val
			if err := n.setVal(t, val); err != nil {
				return 0, Hash{}, err
			}
		}
		mid = batchItem{
			key:  pkey,
			hash: hashLeaf(probed.key, val),
			addr: a,
		}

	case len(inside) == 0:
		// Inner node with no modifications inside its subtree; only before/after splices exist.
		h, err := n.rehash(t, pbit, false)
		if err != nil {
			return 0, Hash{}, err
		}
		mid = batchItem{
			key:  pkey,
			hash: h,
			addr: a,
		}

	default:
		// Inner node with modifications inside its subtree.
		// Mark n dirty before mutating descendants so any intermediate pmem
		// state flushed prior to unwind remains hash-consistent.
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

		lAddr, lHash, err := t.updateChild(origLeft, nbit, inLeft, lp)
		if err != nil {
			return 0, Hash{}, err
		}
		rAddr, rHash, err := t.updateChild(origRight, nbit, inRight, rp)
		if err != nil {
			return 0, Hash{}, err
		}

		// Re-fetch n after recursive calls in case t.mem expanded or n's own
		// threaded leaf slot was reallocated by a descendant value growth.
		n, err = t.child(a)
		if err != nil {
			return 0, Hash{}, err
		}
		h := hashInner(nbit, lHash, rHash)
		var buf [nodeSize]byte
		binary.BigEndian.PutUint16(buf[nodeBitDirty:], uint16(nbit)<<1) // dirty=0
		putAddr(buf[nodeLeft:], lAddr)
		putAddr(buf[nodeRight:], rAddr)
		copy(buf[nodeLeaf:nodeLeaf+addrSize], n[nodeLeaf:nodeLeaf+addrSize])
		copy(buf[nodeIHash:], h[:])
		if err := t.mutate(n[:], buf[:]); err != nil {
			return 0, Hash{}, err
		}
		mid = batchItem{
			key:  pkey,
			hash: h,
			addr: a,
		}
	}

	if len(before) == 0 && len(after) == 0 {
		return mid.addr, mid.hash, nil
	}
	res, err := t.mergeAround(before, mid, after)
	if err != nil {
		return 0, Hash{}, err
	}
	return res.addr, res.hash, nil
}

func (t *diskTree) updateChild(childAddr addr, nbit int, sub []KeyVal, probed *probedLeaf) (addr, Hash, error) {
	if len(sub) > 0 {
		return t.setBatchSubtree(childAddr, nbit, sub, probed)
	}
	child, err := t.child(childAddr)
	if err != nil {
		return 0, Hash{}, err
	}
	h, err := child.rehash(t, nbit, false)
	return childAddr, h, err
}

// A batchItem represents a subtree on the reduction stack during mergeAround.
// If orphan == nil, the subtree is complete (every leaf has an owning node).
// Otherwise orphan is a single new leaf awaiting an ancestor inner node owner:
// either a bare leaf (addr == 0) or a merged subtrie (addr != 0) with one
// unfilled child pointer at holePtr to backpatch once an ancestor adopts orphan.
type batchItem struct {
	key     keyPrefix
	hash    Hash
	addr    addr
	holePtr addr
	orphan  *KeyVal
}

// adopt assigns it's orphan leaf to ownerAddr, backpatching holePtr if it is
// already a subtrie, and returns the child address to store in ownerAddr.
func (t *diskTree) adopt(it batchItem, ownerAddr addr) (addr, KeyVal, error) {
	if it.addr == 0 {
		return ownerAddr, *it.orphan, nil
	}
	if err := t.setAddrAt(it.holePtr, ownerAddr); err != nil {
		return 0, KeyVal{}, err
	}
	return it.addr, *it.orphan, nil
}

// mergeAround folds sorted new keys before, the complete existing/updated
// subtree mid, and sorted new keys after into a single complete subtree.
func (t *diskTree) mergeAround(before []KeyVal, mid batchItem, after []KeyVal) (batchItem, error) {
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
			kv := &kvs[i]
			if err := push(batchItem{
				key:    prefix(kv.Key, maxKeyBits),
				hash:   hashLeaf(kv.Key, kv.Val),
				orphan: kv,
			}); err != nil {
				return err
			}
		}
		return nil
	}

	if err := pushLeaves(before); err != nil {
		return batchItem{}, err
	}
	if err := push(mid); err != nil {
		return batchItem{}, err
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
	if s[0].orphan != nil {
		panic("mpt: internal error: unresolved orphan after mergeAround")
	}
	return s[0], nil
}

func (t *diskTree) mergeBatchItems(x, y batchItem) (batchItem, error) {
	b := x.key.overlap(y.key)
	h := hashInner(b, x.hash, y.hash)

	u, err := t.newNode()
	if err != nil {
		return batchItem{}, err
	}
	uAddr := t.addr(u)

	var leftAddr, rightAddr, holePtr addr
	var owned KeyVal
	var orphan *KeyVal

	switch {
	case y.orphan != nil:
		// u adopts y's orphan. If x also has an orphan, it propagates upward
		// (leaving a hole at u.left if x is a bare leaf).
		rightAddr, owned, err = t.adopt(y, uAddr)
		if err != nil {
			return batchItem{}, err
		}
		leftAddr = x.addr
		orphan = x.orphan
		holePtr = x.holePtr
		if orphan != nil && leftAddr == 0 {
			holePtr = uAddr + nodeLeft
		}
	case x.orphan != nil:
		// y is complete; u adopts x's orphan and the result is complete.
		leftAddr, owned, err = t.adopt(x, uAddr)
		if err != nil {
			return batchItem{}, err
		}
		rightAddr = y.addr
	default:
		panic("mpt: internal error: two complete items in mergeAround")
	}

	if err := u.initClean(t, owned.Key, owned.Val, b, leftAddr, rightAddr, h); err != nil {
		return batchItem{}, err
	}
	return batchItem{
		key:     x.key.truncate(b),
		hash:    h,
		addr:    uAddr,
		holePtr: holePtr,
		orphan:  orphan,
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
