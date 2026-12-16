// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mpt

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func checkDiskInvariants(t *testing.T, tr Tree) {
	t.Helper()
	dt, ok := tr.(*diskTree)
	if !ok {
		return
	}
	root := dt.hdr().root()
	if root.isNil() {
		if dt.hdr().dirty() {
			t.Fatal("dirty header with nil root")
		}
		return
	}
	var walk func(p ptr, pbit int) Hash
	walk = func(p ptr, pbit int) Hash {
		if p.isNil() {
			t.Fatal("nil child pointer in diskTree")
		}
		if p.isLeaf() {
			k, v, err := dt.leafKeyVal(p.addr())
			check(t, err)
			return hashLeaf(k, v)
		}
		n, err := dt.node(p.addr())
		check(t, err)
		nbit := n.bit()
		if nbit <= pbit {
			t.Fatalf("non-increasing split bit %d <= parent %d", nbit, pbit)
		}
		lkey, err := dt.leftmostKey(n.left())
		check(t, err)
		rkey, err := dt.leftmostKey(n.right())
		check(t, err)
		if got := lkey.overlap(rkey); got != nbit {
			t.Fatalf("node split bit = %d, leftmost overlap(left=%x, right=%x) = %d", nbit, lkey, rkey, got)
		}
		if lkey.bit(nbit) != 0 || rkey.bit(nbit) != 1 {
			t.Fatalf("node split bit = %d has wrong child sides: left=%d right=%d", nbit, lkey.bit(nbit), rkey.bit(nbit))
		}
		want := hashInner(nbit, walk(n.left(), nbit), walk(n.right(), nbit))
		if !n.dirty() && n.ihash() != want {
			t.Fatalf("inner node bit=%d hash mismatch: got %v, want %v", nbit, n.ihash(), want)
		}
		return want
	}
	h := walk(root, -1)
	if !dt.hdr().dirty() && h != dt.hdr().hash() {
		t.Fatalf("header hash mismatch: got %v, want %v", dt.hdr().hash(), h)
	}
}

func TestSetBatchValidation(t *testing.T) {
	testImpls(t, func(t *testing.T, newTree func(*testing.T) *testTree) {
		tr := newTree(t).tree
		closed := false
		defer func() {
			if !closed {
				tr.Close()
			}
		}()

		check(t, tr.Set(Key("m"), Val("init")))
		initSnap, err := tr.Snap(1)
		check(t, err)

		// Empty batch is a clean no-op: does not dirty tree or invalidate Path.
		check(t, tr.SetBatch(nil))
		check(t, tr.SetBatch([]KeyVal{}))
		if _, err := tr.Path(Key("m")); err != nil {
			t.Fatalf("Path after empty SetBatch failed: %v", err)
		}

		badBatches := []struct {
			name string
			in   []KeyVal
			want error
		}{
			{"duplicate", []KeyVal{{Key("a"), Val("1")}, {Key("a"), Val("2")}}, ErrKeyOrder},
			{"unsorted", []KeyVal{{Key("z"), Val("1")}, {Key("b"), Val("2")}}, ErrKeyOrder},
			{"oversized_key", []KeyVal{{make(Key, MaxKeyLen+1), Val("1")}}, ErrKeySize},
			{"oversized_val", []KeyVal{{Key("ok"), make(Val, MaxValLen+1)}}, ErrValSize},
		}
		for _, tc := range badBatches {
			if err := tr.SetBatch(tc.in); !errors.Is(err, tc.want) {
				t.Fatalf("%s: got %v, want %v", tc.name, err, tc.want)
			}
		}

		// Tree remains unmodified and clean after all rejected calls.
		if _, err := tr.Path(Key("m")); err != nil {
			t.Fatalf("Path after rejected SetBatch calls failed: %v", err)
		}
		afterSnap, err := tr.Snap(1)
		check(t, err)
		if afterSnap != initSnap {
			t.Fatalf("snapshot changed after rejected SetBatch: %v != %v", afterSnap, initSnap)
		}

		// Non-empty SetBatch marks tree dirty until Snap.
		check(t, tr.SetBatch([]KeyVal{{Key("x"), Val("y")}}))
		if _, err := tr.Path(Key("m")); !errors.Is(err, ErrModifiedTree) {
			t.Fatalf("Path before Snap: got %v, want ErrModifiedTree", err)
		}
		if _, err := tr.Predict([]KeyVal{{Key("z"), Val("w")}}); !errors.Is(err, ErrModifiedTree) {
			t.Fatalf("Predict before Snap: got %v, want ErrModifiedTree", err)
		}

		// Closed tree rejects SetBatch (including empty batch).
		check(t, tr.Close())
		closed = true
		if err := tr.SetBatch(nil); err == nil {
			t.Fatal("SetBatch(nil) on closed tree succeeded, want error")
		}
		if err := tr.SetBatch([]KeyVal{{Key("a"), Val("b")}}); err == nil {
			t.Fatal("SetBatch on closed tree succeeded, want error")
		}
	})
}

func TestSetBatchAllTrees(t *testing.T) {
	testImpls(t, func(t *testing.T, newTree func(*testing.T) *testTree) {
		for _, layout := range []string{"hi", "lo"} {
			t.Run(layout, func(t *testing.T) {
				const B = 3
				const N = 1 << B
				mkKey := func(i int) Key {
					k := make(Key, 32)
					if layout == "hi" {
						k[0] = byte(i) << (8 - B)
					} else {
						k[len(k)-1] = byte(i)
					}
					return k
				}
				for mask := range 1 << N {
					tr := newTree(t).tree
					var kvs []KeyVal
					for i := range N {
						if mask&(1<<i) != 0 {
							kvs = append(kvs, KeyVal{mkKey(i), v(i)})
						}
					}
					check(t, tr.SetBatch(kvs))
					snap, err := tr.Snap(1)
					check(t, err)
					if want := TreeHash(slices.Values(kvs)); snap.Hash != want {
						tr.Close()
						t.Fatalf("mask=%#x cold hash=%v, want %v", mask, snap.Hash, want)
					}
					checkDiskInvariants(t, tr)

					// Apply an incremental batch updating existing keys and inserting the complement.
					var all, delta []KeyVal
					for i := range N {
						val := v(100 + i)
						if mask&(1<<i) == 0 || i%2 == 0 {
							delta = append(delta, KeyVal{mkKey(i), val})
							all = append(all, KeyVal{mkKey(i), val})
						} else {
							all = append(all, KeyVal{mkKey(i), v(i)})
						}
					}
					check(t, tr.SetBatch(delta))
					snap2, err := tr.Snap(2)
					check(t, err)
					if want := TreeHash(slices.Values(all)); snap2.Hash != want {
						tr.Close()
						t.Fatalf("mask=%#x warm hash=%v, want %v", mask, snap2.Hash, want)
					}
					checkDiskInvariants(t, tr)
					tr.Close()
				}
			})
		}
	})
}

func TestSetBatchPaddingAndLeafGrowth(t *testing.T) {
	k1023 := bytes.Repeat([]byte{'a'}, MaxKeyLen-1)
	edgeKeys := []Key{
		Key(""), Key("\x00"), Key("\x00\x00"), Key("\x00\xff"), Key("\x00\xff\x00"), Key("\x00\xff\xff"),
		Key("abc"), Key("abc\x00"), Key("abc\x00\x00"), Key("abc\x00\xfe"), Key("abc\x00\xff"),
		Key("abc\x00\xff\x00"), Key("abc\x00\xff\xff"), Key("abd"),
		k1023, append(bytes.Clone(k1023), 0x00), append(bytes.Clone(k1023), 0xFF),
	}

	var batch []KeyVal
	for i, k := range edgeKeys {
		batch = append(batch, KeyVal{Key: k.Clone(), Val: fmt.Appendf(nil, "val-%d", i)})
	}
	slices.SortFunc(batch, KeyVal.CompareKey)

	ref := newDiskTree()
	defer ref.Close()
	got := newDiskTree()
	defer got.Close()

	for _, kv := range batch {
		check(t, ref.Set(kv.Key, kv.Val))
	}
	check(t, got.SetBatch(batch))

	sRef, err := ref.Snap(1)
	check(t, err)
	sGot, err := got.Snap(1)
	check(t, err)
	if sGot != sRef {
		t.Fatalf("padding edge snapshot mismatch: got %v, want %v", sGot, sRef)
	}
	checkDiskInvariants(t, got)

	// Grow leaves past 256B alongside new insertions to force leaf relocation.
	var batch2 []KeyVal
	for i, kv := range batch {
		if i%2 == 0 {
			batch2 = append(batch2, KeyVal{Key: kv.Key.Clone(), Val: bytes.Repeat([]byte{byte('A' + i)}, 300)})
		}
	}
	batch2 = append(batch2,
		KeyVal{Key: Key("abc\x00\x7f"), Val: bytes.Repeat([]byte{'Z'}, 400)},
		KeyVal{Key: Key(" middle"), Val: Val("short")},
	)
	slices.SortFunc(batch2, KeyVal.CompareKey)

	for _, kv := range batch2 {
		check(t, ref.Set(kv.Key, kv.Val))
	}
	check(t, got.SetBatch(batch2))

	sRef2, err := ref.Snap(2)
	check(t, err)
	sGot2, err := got.Snap(2)
	check(t, err)
	if sGot2 != sRef2 {
		t.Fatalf("batch2 snapshot mismatch: got %v, want %v", sGot2, sRef2)
	}
	checkDiskInvariants(t, got)

	for _, kv := range batch {
		pRef, err := ref.Path(kv.Key)
		check(t, err)
		pGot, err := got.Path(kv.Key)
		check(t, err)
		if !bytes.Equal(pRef, pGot) {
			t.Fatalf("Path(%x) mismatch:\ngot  %x\nwant %x", kv.Key, pGot, pRef)
		}
	}

	// Single-leaf root value growth must update hdrRoot when the leaf relocates.
	singleRef := newDiskTree()
	defer singleRef.Close()
	singleGot := newDiskTree()
	defer singleGot.Close()
	for ver, b := range [][]KeyVal{
		{{Key: Key("solo"), Val: Val("v1")}},
		{{Key: Key("solo"), Val: bytes.Repeat([]byte{'X'}, 300)}},
		{
			{Key: Key("aaa"), Val: Val("before")},
			{Key: Key("solo"), Val: bytes.Repeat([]byte{'Y'}, 600)},
			{Key: Key("zzz"), Val: Val("after")},
		},
	} {
		for _, kv := range b {
			check(t, singleRef.Set(kv.Key, kv.Val))
		}
		check(t, singleGot.SetBatch(b))
		sr, err := singleRef.Snap(int64(ver + 1))
		check(t, err)
		sg, err := singleGot.Snap(int64(ver + 1))
		check(t, err)
		if sg != sr {
			t.Fatalf("single-leaf step %d: Snap=%v, want %v", ver, sg, sr)
		}
		checkDiskInvariants(t, singleGot)
	}
}

func TestSetBatchDifferentialRandom(t *testing.T) {
	r := rand.New(rand.NewPCG(20261124, 99))
	genKey := func(id int) Key {
		var b [8]byte
		binary.BigEndian.PutUint64(b[:], uint64(id))
		h := sha256.Sum256(b[:])
		switch id % 4 {
		case 0:
			return fmt.Appendf(nil, "uk.co.domain-%04d.sub-%x", id%64, h[:6])
		case 1:
			return fmt.Appendf(nil, "com.example.host-%03d.%x", id%32, h[:10])
		case 2:
			return Key(bytes.Clone(h[:1+id%32]))
		default:
			return Key(bytes.Clone(h[:]))
		}
	}
	genVal := func(round, id int) Val {
		n := 16 + (round*37+id*13)%180
		out := make(Val, n)
		var b [8]byte
		binary.BigEndian.PutUint64(b[:], uint64(round)<<32|uint64(id))
		h := sha256.Sum256(b[:])
		for i := range out {
			out[i] = h[i%32] ^ byte(i)
		}
		return out
	}

	dir := t.TempDir()
	ref := NewMemTree()
	defer ref.Close()
	batchMem := NewMemTree()
	defer batchMem.Close()
	batchDisk, err := Create(filepath.Join(dir, "t1"), filepath.Join(dir, "t2"), filepath.Join(dir, "leaf"))
	check(t, err)
	defer func() {
		if batchDisk != nil {
			batchDisk.Close()
		}
	}()

	var activeKeys []Key
	seen := make(map[string]bool)
	batchSizes := []int{1, 1, 5, 25, 120, 400, 80, 1, 250, 60, 150, 50}
	var ver int64

	for round, bsize := range batchSizes {
		// Interleave a standalone Set before SetBatch without Snap.
		if round%4 == 2 {
			soloK := genKey(1_000_000 + round)
			soloV := genVal(round, 999999)
			if !seen[string(soloK)] {
				seen[string(soloK)] = true
				activeKeys = append(activeKeys, soloK)
			}
			for _, tr := range []Tree{ref, batchMem, batchDisk} {
				check(t, tr.Set(soloK, soloV))
			}
		}

		m := make(map[string]Val, bsize)
		for len(m) < bsize {
			var k Key
			if len(activeKeys) > 0 && r.IntN(100) < 35 {
				k = activeKeys[r.IntN(len(activeKeys))]
			} else {
				k = genKey(r.IntN(50000) + round*10000)
				if !seen[string(k)] {
					seen[string(k)] = true
					activeKeys = append(activeKeys, k)
				}
			}
			m[string(k)] = genVal(round, len(m))
		}
		changes := make([]KeyVal, 0, len(m))
		for ks, val := range m {
			changes = append(changes, KeyVal{Key: Key(ks), Val: val})
		}
		slices.SortFunc(changes, KeyVal.CompareKey)

		var predicted Hash
		havePredict := round%4 != 2
		if havePredict {
			predicted, err = batchDisk.Predict(changes)
			check(t, err)
		}

		for _, kv := range changes {
			check(t, ref.Set(kv.Key, kv.Val))
		}
		check(t, batchMem.SetBatch(changes))
		check(t, batchDisk.SetBatch(changes))

		// Test back-to-back SetBatch without an intervening Snap.
		if round == 5 {
			extra := []KeyVal{
				{Key: Key("00-back-to-back"), Val: Val("v1")},
				{Key: Key("zz-back-to-back"), Val: Val("v2")},
			}
			for _, kv := range extra {
				check(t, ref.Set(kv.Key, kv.Val))
			}
			check(t, batchMem.SetBatch(extra))
			check(t, batchDisk.SetBatch(extra))
			havePredict = false
		}

		ver++
		wantSnap, err := ref.Snap(ver)
		check(t, err)
		if havePredict && predicted != wantSnap.Hash {
			t.Fatalf("round %d: Predict=%v != Snap=%v", round, predicted, wantSnap.Hash)
		}
		for name, tr := range map[string]Tree{"batchMem": batchMem, "batchDisk": batchDisk} {
			gotSnap, err := tr.Snap(ver)
			check(t, err)
			if gotSnap != wantSnap {
				t.Fatalf("round %d (%s): Snap=%v, want %v", round, name, gotSnap, wantSnap)
			}
			checkDiskInvariants(t, tr)
		}
	}

	// Sync, close, reopen from disk, and verify full Scan and snapshot match ref.
	check(t, batchDisk.Sync())
	check(t, batchDisk.Close())
	batchDisk = nil

	reopen, err := Open(filepath.Join(dir, "t1"), filepath.Join(dir, "t2"), filepath.Join(dir, "leaf"))
	check(t, err)
	defer reopen.Close()

	gotVer, gotExact := reopen.Version()
	if gotVer != ver || !gotExact {
		t.Fatalf("reopen Version() = (%d, %v), want (%d, true)", gotVer, gotExact, ver)
	}
	wantSnap, err := ref.Snap(-1)
	check(t, err)
	gotSnap, err := reopen.Snap(-1)
	check(t, err)
	if gotSnap != wantSnap {
		t.Fatalf("reopen Snap(-1) = %v, want %v", gotSnap, wantSnap)
	}
	checkDiskInvariants(t, reopen)

	var wantAll, gotAll []KeyVal
	for kv, err := range ref.Scan(nil) {
		check(t, err)
		wantAll = append(wantAll, KeyVal{kv.Key.Clone(), kv.Val.Clone()})
	}
	for kv, err := range reopen.Scan(nil) {
		check(t, err)
		gotAll = append(gotAll, KeyVal{kv.Key.Clone(), kv.Val.Clone()})
	}
	if !slices.EqualFunc(wantAll, gotAll, KeyVal.Equal) {
		t.Fatalf("reopen full Scan mismatch (len %d vs %d)", len(gotAll), len(wantAll))
	}
}

type hookFile struct {
	memFile
	onWrite func()
}

func (h *hookFile) WriteAt(b []byte, off int64) (int, error) {
	n, err := h.memFile.WriteAt(b, off)
	if h.onWrite != nil {
		h.onWrite()
	}
	return n, err
}

func TestSetBatchCrashRecovery(t *testing.T) {
	for _, tc := range []struct {
		name     string
		seedMode string
	}{
		{"cold_empty_tree", "empty"},
		{"warm_non_empty_tree", "multi"},
		{"single_leaf_growth", "single"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var files [3]memFile
			xtree, err := New(&files[0], &files[1], &files[2])
			check(t, err)
			dt := xtree.(*diskTree)

			targetVer := int64(1)
			var beforeSnap Snapshot
			var batch []KeyVal
			switch tc.seedMode {
			case "multi":
				var v1Batch []KeyVal
				for i := range 20 {
					v1Batch = append(v1Batch, KeyVal{Key: Key(v(i * 3)), Val: v(i)})
				}
				slices.SortFunc(v1Batch, KeyVal.CompareKey)
				check(t, dt.SetBatch(v1Batch))
				beforeSnap, err = dt.Snap(1)
				check(t, err)
				check(t, dt.Sync())
				targetVer = 2
				for i := range 25 {
					batch = append(batch, KeyVal{Key: Key(v(i * 2)), Val: v(1000 + i)})
				}
			case "single":
				check(t, dt.Set(Key("solo"), Val("short")))
				beforeSnap, err = dt.Snap(1)
				check(t, err)
				check(t, dt.Sync())
				targetVer = 2
				batch = []KeyVal{
					{Key: Key("aaa"), Val: Val("before")},
					{Key: Key("solo"), Val: bytes.Repeat([]byte{'X'}, 300)},
					{Key: Key("zzz"), Val: Val("after")},
				}
			default:
				beforeSnap, err = dt.Snap(0)
				check(t, err)
				check(t, dt.Sync())
				for i := range 25 {
					batch = append(batch, KeyVal{Key: Key(v(i * 2)), Val: v(1000 + i)})
				}
			}
			slices.SortFunc(batch, KeyVal.CompareKey)

			wantHash, err := dt.Predict(batch)
			check(t, err)
			check(t, dt.Close())

			type diskSnap struct{ f0, f1, f2 []byte }
			var states []diskSnap
			var hfiles [3]*hookFile
			snapshotAll := func() {
				states = append(states, diskSnap{
					f0: bytes.Clone(hfiles[0].data),
					f1: bytes.Clone(hfiles[1].data),
					f2: bytes.Clone(hfiles[2].data),
				})
			}
			for i := range 3 {
				hfiles[i] = &hookFile{memFile: memFile{data: bytes.Clone(files[i].data)}, onWrite: snapshotAll}
			}

			xtree2, err := New(hfiles[0], hfiles[1], hfiles[2])
			check(t, err)
			dt2 := xtree2.(*diskTree)
			defer dt2.Close()
			dt2.pmem.SetConstantFlushing(true)

			check(t, dt2.SetBatch(batch))
			_, err = dt2.Snap(targetVer)
			check(t, err)
			check(t, dt2.Sync())

			if len(states) < 4 {
				t.Fatalf("expected intermediate states, got %d", len(states))
			}

			reopenState := func(st diskSnap) Tree {
				rec, err := New(
					&memFile{data: bytes.Clone(st.f0)},
					&memFile{data: bytes.Clone(st.f1)},
					&memFile{data: bytes.Clone(st.f2)},
				)
				check(t, err)
				return rec
			}

			stride := max(1, len(states)/40)
			var indices []int
			for idx := 0; idx < len(states); idx += stride {
				indices = append(indices, idx)
			}
			if last := len(states) - 1; indices[len(indices)-1] != last {
				indices = append(indices, last)
			}
			for _, idx := range indices {
				st := states[idx]

				// Direct Snap(-1) on any crashed intermediate state must stay valid.
				rec := reopenState(st)
				checkDiskInvariants(t, rec)
				_, err := rec.Snap(-1)
				check(t, err)
				checkDiskInvariants(t, rec)
				check(t, rec.Close())

				// Replay recovery via both Set and SetBatch.
				for _, useBatchReplay := range []bool{false, true} {
					rec := reopenState(st)
					checkDiskInvariants(t, rec)
					ver, exact := rec.Version()
					if ver < targetVer-1 {
						rec.Close()
						t.Fatalf("state %d: version=%d < %d", idx, ver, targetVer-1)
					}
					if ver == targetVer-1 && exact {
						snap, err := rec.Snap(-1)
						check(t, err)
						if snap.Hash != beforeSnap.Hash {
							rec.Close()
							t.Fatalf("state %d: exact ver=%d hash=%v, want %v", idx, ver, snap.Hash, beforeSnap.Hash)
						}
					} else if ver == targetVer-1 && !exact {
						if useBatchReplay {
							check(t, rec.SetBatch(batch))
						} else {
							for _, kv := range batch {
								check(t, rec.Set(kv.Key, kv.Val))
							}
						}
						snap, err := rec.Snap(targetVer)
						check(t, err)
						if snap.Hash != wantHash {
							rec.Close()
							t.Fatalf("state %d (batchReplay=%v): hash=%v, want %v", idx, useBatchReplay, snap.Hash, wantHash)
						}
					} else if ver == targetVer {
						snap, err := rec.Snap(-1)
						check(t, err)
						if snap.Hash != wantHash {
							rec.Close()
							t.Fatalf("state %d: ver=%d hash=%v, want %v", idx, targetVer, snap.Hash, wantHash)
						}
					}
					checkDiskInvariants(t, rec)
					check(t, rec.Close())
				}
			}
		})
	}
}

func TestSetBatchTornValueRecovery(t *testing.T) {
	corruptLeafVal := func(t *testing.T, dt *diskTree, target Key) {
		t.Helper()
		pl, err := dt.probeSubtree(dt.hdr().root(), -1, target)
		check(t, err)
		if !bytes.Equal(pl.key, target) {
			t.Fatalf("probeSubtree found %q, want %q", pl.key, target)
		}
		_, kvn := binary.Uvarint(pl.buf[2:])
		vstart := 2 + kvn + len(pl.key)
		// Overwrite vallen+val bytes with 0xff so decoding the value fails,
		// simulating a crash mid-overwrite while leaving total and key intact.
		junk := bytes.Repeat([]byte{0xff}, len(pl.buf)-vstart)
		check(t, dt.pmem.WriteDisk(junk, int64(pl.ptr.addr())+int64(vstart)))
	}

	seed := []KeyVal{
		{Key: Key("a"), Val: bytes.Repeat([]byte{'a'}, 16)},
		{Key: Key("m"), Val: bytes.Repeat([]byte{'m'}, 16)},
		{Key: Key("z"), Val: bytes.Repeat([]byte{'z'}, 16)},
	}

	for _, tc := range []struct {
		name    string
		replay  []KeyVal
		wantErr error
	}{
		{
			name:   "direct_overwrite",
			replay: []KeyVal{{Key: Key("m"), Val: Val("repaired")}},
		},
		{
			name: "neighbor_probes_torn_leaf_before_overwrite",
			replay: []KeyVal{
				{Key: Key("l"), Val: Val("left-neighbor")},
				{Key: Key("m"), Val: bytes.Repeat([]byte{'R'}, 64)},
				{Key: Key("n"), Val: Val("right-neighbor")},
			},
		},
		{
			name:    "untouched_torn_leaf_still_errors",
			replay:  []KeyVal{{Key: Key("l"), Val: Val("does-not-repair-m")}},
			wantErr: errCorrupt,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var files [3]memFile
			tr, err := New(&files[0], &files[1], &files[2])
			check(t, err)
			defer tr.Close()

			ref := NewMemTree()
			defer ref.Close()
			for _, kv := range seed {
				check(t, tr.Set(kv.Key, kv.Val))
				check(t, ref.Set(kv.Key, kv.Val))
			}
			_, err = tr.Snap(1)
			check(t, err)
			check(t, tr.Sync())

			dt := tr.(*diskTree)
			check(t, dt.hdr().setExact(dt, false))
			check(t, dt.pmem.Sync())
			corruptLeafVal(t, dt, Key("m"))

			err = tr.SetBatch(tc.replay)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("SetBatch err = %v, want %v", err, tc.wantErr)
				}
				return
			}
			check(t, err)
			for _, kv := range tc.replay {
				check(t, ref.Set(kv.Key, kv.Val))
			}
			gotSnap, err := tr.Snap(2)
			check(t, err)
			wantSnap, err := ref.Snap(2)
			check(t, err)
			if gotSnap != wantSnap {
				t.Fatalf("Snap = %v, want %v", gotSnap, wantSnap)
			}
			checkDiskInvariants(t, tr)
		})
	}
}

func TestSetBatchAfterLazyHash(t *testing.T) {
	prevLazy := lazyHash
	lazyHash = true
	defer func() { lazyHash = prevLazy }()

	for _, tc := range []struct {
		name  string
		batch []KeyVal
	}{
		{
			name: "inside_existing_prefix",
			batch: []KeyVal{
				{Key: Key("mm1"), Val: Val("updated")},
				{Key: Key("mm2"), Val: Val("new-inside")},
				{Key: Key("mm4"), Val: Val("new-inside-2")},
			},
		},
		{
			name: "diverge_outside_existing_prefix",
			batch: []KeyVal{
				{Key: Key("00-before"), Val: Val("before")},
				{Key: Key("zz-after"), Val: Val("after")},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var files [3]memFile
			tr, err := New(&files[0], &files[1], &files[2])
			check(t, err)
			defer tr.Close()

			ref := NewMemTree()
			defer ref.Close()

			for _, kv := range []KeyVal{
				{Key: Key("mm0"), Val: Val("v0")},
				{Key: Key("mm1"), Val: Val("v1")},
				{Key: Key("mm3"), Val: Val("v3")},
				{Key: Key("mm5"), Val: Val("v5")},
			} {
				check(t, tr.Set(kv.Key, kv.Val))
				check(t, ref.Set(kv.Key, kv.Val))
			}

			// Do not Snap yet: inner nodes remain dirty from lazyHash Set calls.
			check(t, tr.SetBatch(tc.batch))
			for _, kv := range tc.batch {
				check(t, ref.Set(kv.Key, kv.Val))
			}

			// Verify zero dirty inner nodes remain before Snap.
			dt := tr.(*diskTree)
			var assertClean func(p ptr)
			assertClean = func(p ptr) {
				if p.isNil() || p.isLeaf() {
					return
				}
				n, err := dt.node(p.addr())
				check(t, err)
				if n.dirty() {
					t.Fatalf("inner node bit=%d still dirty after SetBatch", n.bit())
				}
				assertClean(n.left())
				assertClean(n.right())
			}
			assertClean(dt.hdr().root())

			gotSnap, err := tr.Snap(1)
			check(t, err)
			wantSnap, err := ref.Snap(1)
			check(t, err)
			if gotSnap != wantSnap {
				t.Fatalf("Snap = %v, want %v", gotSnap, wantSnap)
			}
			checkDiskInvariants(t, tr)
		})
	}
}

func TestSetBatchCorruptPointers(t *testing.T) {
	newTree := func(t *testing.T, keys ...Key) *diskTree {
		t.Helper()
		var files [3]memFile
		tr, err := New(&files[0], &files[1], &files[2])
		check(t, err)
		for _, k := range keys {
			check(t, tr.Set(k, Val("v")))
		}
		_, err = tr.Snap(1)
		check(t, err)
		return tr.(*diskTree)
	}

	for _, tc := range []struct {
		name    string
		seed    []Key
		corrupt func(t *testing.T, dt *diskTree)
		batch   []KeyVal
	}{
		{
			name: "zero_child",
			seed: []Key{Key("a"), Key("z")},
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, 0))
			},
			batch: []KeyVal{{Key: Key("z"), Val: Val("v2")}},
		},
		{
			name: "misaligned_child",
			seed: []Key{Key("a"), Key("m"), Key("z")},
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, hdrSize+2))
			},
			batch: []KeyVal{{Key: Key("z"), Val: Val("v2")}},
		},
		{
			name: "cyclic_left_child",
			seed: []Key{Key("a"), Key("z")},
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeLeft, addr(root)))
			},
			batch: []KeyVal{{Key: Key("a"), Val: Val("v2")}},
		},
		{
			name: "wrong_side_leaf_with_self_cycle",
			seed: []Key{Key("a"), Key("z")},
			corrupt: func(t *testing.T, dt *diskTree) {
				// Root splits "a" (bit3=0) vs "z" (bit3=1). Place leaf("z") on
				// left and self-cycle on right so probing "a" succeeds with
				// leaf("z") and setBatchSubtree routes probed into the cycle.
				root := dt.hdr().root()
				n, err := dt.node(root.addr())
				check(t, err)
				zLeaf := n.right()
				check(t, dt.setAddrAt(root.addr()+nodeLeft, addr(zLeaf)))
				check(t, dt.setAddrAt(root.addr()+nodeRight, addr(root)))
			},
			batch: []KeyVal{
				{Key: Key("a"), Val: Val("v1")},
				{Key: Key("z"), Val: Val("v2")},
			},
		},
		{
			name: "untouched_child_non_monotonic_bit",
			seed: []Key{Key("a"), Key("p"), Key("z")},
			corrupt: func(t *testing.T, dt *diskTree) {
				// Root splits on bit 3 ("a" vs {"p","z"}); corrupt right child's
				// split bit down to 3 (<= parent bit 3) while updating only left.
				root := dt.hdr().root()
				n, err := dt.node(root.addr())
				check(t, err)
				rChild, err := dt.node(n.right().addr())
				check(t, err)
				var buf [2]byte
				binary.BigEndian.PutUint16(buf[:], uint16(n.bit())<<1)
				check(t, dt.mutate(rChild[nodeBitDirty:nodeBitDirty+2], buf[:]))
			},
			batch: []KeyVal{{Key: Key("a"), Val: Val("v2")}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dt := newTree(t, tc.seed...)
			defer dt.Close()
			tc.corrupt(t, dt)
			if err := dt.SetBatch(tc.batch); err != errCorrupt {
				t.Fatalf("%s: SetBatch err = %v, want errCorrupt", tc.name, err)
			}
		})
	}
}

func generateBenchBatch(seed uint64, startID, count int, valEpoch uint64) []KeyVal {
	tlds := []string{"com", "com", "net", "org", "io", "dev", "de", "uk.co"}
	subs := []string{"www", "api", "cdn", "mail", "auth", "app", "edge", "portal"}
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	kvs := make([]KeyVal, count)
	valArena := make([]byte, count*32)
	keyArena := make([]byte, 0, count*32)
	numDomains := max(256, (startID+count)/8)

	for i := range count {
		id := startID + i
		startOff := len(keyArena)
		keyArena = fmt.Appendf(keyArena, "%s.dom%05x.%s-%06x",
			tlds[id%len(tlds)], r.IntN(numDomains), subs[(id/3)%len(subs)], id)
		k := Key(keyArena[startOff:len(keyArena):len(keyArena)])

		var vb [16]byte
		binary.LittleEndian.PutUint64(vb[:8], uint64(id))
		binary.LittleEndian.PutUint64(vb[8:], valEpoch)
		sum := sha256.Sum256(vb[:])
		v := Val(valArena[i*32 : (i+1)*32 : (i+1)*32])
		copy(v, sum[:])
		kvs[i] = KeyVal{Key: k, Val: v}
	}
	slices.SortFunc(kvs, KeyVal.CompareKey)
	return kvs
}

func copyBenchTree(srcDir, dstDir string) error {
	for _, name := range []string{"t1", "t2", "leaf"} {
		in, err := os.Open(filepath.Join(srcDir, name))
		if err != nil {
			return err
		}
		out, err := os.OpenFile(filepath.Join(dstDir, name), os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o666)
		if err != nil {
			in.Close()
			return err
		}
		_, err = io.Copy(out, in)
		in.Close()
		if err != nil {
			out.Close()
			return err
		}
		if err := out.Close(); err != nil {
			return err
		}
	}
	return nil
}

func BenchmarkSetBatch(b *testing.B) {
	cold10k := generateBenchBatch(42, 0, 10_000, 1)
	warm2k := generateBenchBatch(99, 10_000, 1_600, 2)
	for i := range 400 {
		kv := cold10k[i*25]
		warm2k = append(warm2k, KeyVal{Key: kv.Key, Val: bytes.Repeat([]byte{byte(i)}, 32)})
	}
	slices.SortFunc(warm2k, KeyVal.CompareKey)

	baseDir := b.TempDir()
	baseTr, err := Create(filepath.Join(baseDir, "t1"), filepath.Join(baseDir, "t2"), filepath.Join(baseDir, "leaf"))
	if err != nil {
		b.Fatal(err)
	}
	if err := baseTr.SetBatch(cold10k); err != nil {
		b.Fatal(err)
	}
	if _, err := baseTr.Snap(1); err != nil {
		b.Fatal(err)
	}
	if err := baseTr.Close(); err != nil {
		b.Fatal(err)
	}

	modes := []struct {
		name     string
		lazy     bool
		useBatch bool
	}{
		{"Set_Eager", false, false},
		{"Set_LazyHash", true, false},
		{"SetBatch", false, true},
	}

	for _, sc := range []struct {
		name  string
		warm  bool
		batch []KeyVal
	}{
		{"Cold_10K", false, cold10k},
		{"Warm_2K_on_10K", true, warm2k},
	} {
		for _, m := range modes {
			b.Run(sc.name+"/"+m.name, func(b *testing.B) {
				prevLazy := lazyHash
				lazyHash = m.lazy
				defer func() { lazyHash = prevLazy }()

				dir := b.TempDir()
				b.ReportAllocs()
				for b.Loop() {
					b.StopTimer()
					var tr Tree
					var err error
					if sc.warm {
						if err := copyBenchTree(baseDir, dir); err != nil {
							b.Fatal(err)
						}
						tr, err = Open(filepath.Join(dir, "t1"), filepath.Join(dir, "t2"), filepath.Join(dir, "leaf"))
					} else {
						for _, name := range []string{"t1", "t2", "leaf"} {
							_ = os.Remove(filepath.Join(dir, name))
						}
						tr, err = Create(filepath.Join(dir, "t1"), filepath.Join(dir, "t2"), filepath.Join(dir, "leaf"))
					}
					if err != nil {
						b.Fatal(err)
					}
					b.StartTimer()

					if m.useBatch {
						if err := tr.SetBatch(sc.batch); err != nil {
							b.Fatal(err)
						}
					} else {
						for _, kv := range sc.batch {
							if err := tr.Set(kv.Key, kv.Val); err != nil {
								b.Fatal(err)
							}
						}
					}
					if _, err := tr.Snap(2); err != nil {
						b.Fatal(err)
					}

					b.StopTimer()
					_ = tr.Close()
					b.StartTimer()
				}
			})
		}
	}
}
