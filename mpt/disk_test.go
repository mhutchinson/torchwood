// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mpt

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"runtime/debug"
	"slices"
	"testing"

	"filippo.io/torchwood/mpt/internal/pmem"
)

func init() {
	// On macOS, span.Reserve+UnsafeUnmap takes time linear in MaxMem, about 1-2µs per GB.
	// The default 16 TB MaxMem implies about 30ms of overhead for every disk tree we create
	// and destroy. Cut MaxMem to 1GB so that this overhead doesn't dominate our costs.
	// On an M3 MacBook Pro (2023), this call cuts 'go test' time from 42s to 1s.
	pmem.SetMaxMem(1 << 30)
}

// A memFile is an in-memory file with ReadAt, WriteAt, Close, and Sync methods.
type memFile struct {
	readOnly bool
	data     []byte
}

func (f *memFile) ReadAt(data []byte, off int64) (int, error) {
	if off < 0 || off >= int64(len(f.data)) {
		return 0, io.EOF
	}
	n := copy(data, f.data[off:])
	if n < len(data) {
		return n, io.ErrUnexpectedEOF
	}
	return n, nil
}

func (f *memFile) WriteAt(data []byte, off int64) (int, error) {
	if f.readOnly {
		panic("write to read-only file")
	}
	if off > int64(len(f.data)) {
		// Fill hole in file.
		f.data = append(f.data, make([]byte, int(off)-len(f.data))...)
	}
	n := copy(f.data[off:], data)
	f.data = append(f.data, data[n:]...)
	return len(data), nil
}

func (f *memFile) Close() error {
	return nil
}

func (f *memFile) Sync() error {
	return nil
}

func memHash(t *diskTree) string {
	h := sha256.New()
	h.Write(t.mem)
	switch f := t.leaf.(type) {
	default:
		panic(fmt.Sprintf("unknown leaf type %T", t.leaf))
	case *memFile:
		h.Write(f.data)
	case *testFile:
		h.Write(f.data)
	}
	s := base64.StdEncoding.EncodeToString(h.Sum(nil))
	return fmt.Sprintf("%s/%#x", s[:7], len(t.mem))
}

// A tester is a two-file simulator that checks after each write that
// reopening the disk works properly, even if the write only happens
// partially or even gets corrupted (unlikely but we can handle it).
type tester struct {
	t      *testing.T
	tree   *diskTree       // in-memory tree
	file   [3]testFile     // files backing tree
	valid  map[string]bool // hashes of acceptable tree memory images
	replay []int           // replay log for recovery
}

// A testFile is a single simulated file.
type testFile struct {
	memFile
	tester *tester
}

func (f *testFile) name() string {
	if f.tester == nil {
		return "???"
	}
	for i := range 3 {
		if f == &f.tester.file[i] {
			return fmt.Sprint("file", i+1)
		}
	}
	return "???"
}

func (f *testFile) clone() *memFile {
	return &memFile{readOnly: true, data: bytes.Clone(f.data)}
}

// WriteAt writes to the test file.
func (f *testFile) WriteAt(data []byte, off int64) (int, error) {
	f.tester.t.Logf("%s write %#x+%#x = %#x", f.name(), off, len(data), off+int64(len(data)))
	return f.memFile.WriteAt(data, off)
}

// Sync syncs the test file.
func (f *testFile) Sync() error {
	if f.tester == nil {
		panic("sync of read-only file")
	}

	f.tester.t.Logf("%s sync at %#x", f.name(), len(f.data))
	return nil
}

func (tt *tester) markOK() {
	h := memHash(tt.tree)
	tt.t.Logf("ok %v", h)
	tt.valid[h] = true
}

func (tt *tester) test(minVer int64, minExact bool) {
	tt.try(&tt.file[0], minVer, minExact)
	tt.try(&tt.file[1], minVer, minExact)
}

// try tries reopening the files with various i/o problems.
func (tt *tester) try(f *testFile, minVer int64, minExact bool) {
	if tt.tree == nil {
		// Initial tree not created yet.
		return
	}

	// Test file with write actually succeeding.
	tt.reopen(minVer, minExact, "as written")
}

func (tt *tester) reopen(minVer int64, minExact bool, format string, args ...any) {
	kind := fmt.Sprintf(format, args...)
	f1 := tt.file[0].clone()
	f2 := tt.file[1].clone()
	f3 := tt.file[2].clone()
	f3.readOnly = false
	tree, err := New(f1, f2, f3)
	if err != nil {
		tt.t.Fatalf("reopen: %s: %v", kind, err)
	}
	defer tree.Close()

	version, exact := tree.Version()
	if err != nil {
		tt.t.Fatalf("reopen: %s: %v", kind, err)
	}
	if version < minVer || minExact != exact {
		tt.t.Fatalf("reopen: %s: version = %d,%v, want ≥ %d,%v", kind, version, exact, minVer, minExact)
	}
	if !exact {
		f1.readOnly = false
		f2.readOnly = false

		// Find [-1, version] marking snapshot of recorded version.
		i := 0
		if version > 0 {
			for i < len(tt.replay) && (tt.replay[i] != -1 || int64(tt.replay[i+1]) != version) {
				i += 2
			}
			if i >= len(tt.replay) {
				tt.t.Fatalf("reopen: %s: recover %d %v: cannot find version %d", kind, version, exact, version)
			}
			i += 2
		}
		// Replay rest of log.
		for ; i < len(tt.replay); i += 2 {
			if tt.replay[i] == -1 {
				if _, err := tree.Snap(int64(tt.replay[i+1])); err != nil {
					tt.t.Fatalf("reopen: %s: Snap: %v", kind, err)
				}
			} else {
				if err := tree.Set(Key(v(tt.replay[i])), v(tt.replay[i+1])); err != nil {
					tt.t.Fatalf("reopen: %s: Set: %v", kind, err)
				}
			}
		}
	}

	h := memHash(tree.(*diskTree))
	if !tt.valid[h] {
		tt.t.Fatalf("reopen (%d %d): %s: (%d %v): invalid hash %v want %v\n\n%s\nactual tree:\n%s\nrecovered tree:\n%s\nactual leaf:\n%s\nrecovered leaf (%v):\n%s",
			len(tt.file[0].data), len(tt.file[1].data), kind,
			version, exact,
			h, slices.Sorted(maps.Keys(tt.valid)),
			debug.Stack(),
			hexDump(tt.tree.mem),
			hexDump(tree.(*diskTree).mem),
			hexDump(tt.tree.leaf.(*testFile).data),
			tree.(*diskTree).leaf.(*memFile) == f3,
			hexDump(tree.(*diskTree).leaf.(*memFile).data))
	}
}

func hexDump(data []byte) string {
	return hex.Dump(data[:min(len(data), 1024)])
}

// TODO maybe for testing enable a pmem mode that
// writes every mutation to a separate patch,
// and then reopen after every file write?

func TestDiskRecovery(t *testing.T) {
	for i := range 10 {
		t.Run(fmt.Sprint(i), testDiskRecovery)
	}
}

func testDiskRecovery(t *testing.T) {
	tt := &tester{t: t}
	for i := range tt.file {
		tt.file[i].tester = tt
	}

	xtree, err := New(&tt.file[0], &tt.file[1], &tt.file[2])
	if err != nil {
		t.Fatal(err)
	}
	tree := xtree.(*diskTree)
	defer tree.Close() // release pmem on test failure

	tree.pmem.SetConstantFlushing(true)
	tt.tree = tree
	tt.valid = make(map[string]bool)
	tt.markOK()
	version := int64(0)
	exact := false
	syncVersion := version
	syncExact := false

	for range 10 {
		switch r := rand.N(10); r {
		default:
			i := rand.N(100)
			j := rand.N(100)
			t.Logf("set %d %d", i, j)
			tt.replay = append(tt.replay, i, j)
			check(t, tree.Set(Key(v(i)), v(j)))
			exact = false
			syncExact = false
			tt.markOK()
			tt.test(syncVersion, syncExact)

		case 0, 1:
			version++
			exact = true
			t.Logf("snap %d", version)
			tt.replay = append(tt.replay, -1, int(version))
			_, err := tree.Snap(version)
			check(t, err)
			tt.markOK()
			tt.test(syncVersion, syncExact)
			fallthrough

		case 3:
			t.Log("sync")
			check(t, tree.Sync())
			_, exact = tree.Version()
			syncVersion = version
			syncExact = exact
			clear(tt.valid)
			tt.markOK()
			tt.test(syncVersion, syncExact)
		}
	}

	check(t, tree.Close())
}

func TestDiskReopen(t *testing.T) {
	// Test that very basic tree written to disk can be reopened, restored.
	// Simulations are all well and good, but test real files a bit too.
	dir := t.TempDir()
	tree1, err := Create(dir+"/tree1", dir+"/tree2", dir+"/disk")
	if err != nil {
		t.Fatal(err)
	}
	check(t, err)
	defer tree1.Close()

	for i := range 10 {
		check(t, tree1.Set(Key(v(i)), v(i)))
	}

	_, err = tree1.Snap(1)
	check(t, err)
	check(t, tree1.Sync())

	tree2, err := Open(dir+"/tree1", dir+"/tree2", dir+"/disk")
	check(t, err)
	defer tree2.Close()

	if !bytes.Equal(tree1.(*diskTree).mem, tree2.(*diskTree).mem) {
		t.Fatalf("tree memory differs\n\n%s\n\n%s",
			hex.Dump(tree1.(*diskTree).mem[:1024]),
			hex.Dump(tree2.(*diskTree).mem[:1024]))
	}
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func diskSize(tree Tree) int64 {
	return tree.(*diskTree).pmem.DiskSize()
}

func TestSetOverwriteDiskSize(t *testing.T) {
	key := Key("testkey")
	val := func(n int, fill byte) Val {
		v := make(Val, n)
		for i := range v {
			v[i] = fill
		}
		return v
	}

	t.Run("same_size", func(t *testing.T) {
		tree := newDiskTree()
		defer tree.Close()

		check(t, tree.Set(key, val(100, 'a')))
		check(t, tree.Set(key, val(200, 'b'))) // grow to establish a 200-byte slot
		size := diskSize(tree)

		check(t, tree.Set(key, val(200, 'c'))) // same size
		if got := diskSize(tree); got != size {
			t.Fatalf("same-size overwrite grew disk: %d -> %d", size, got)
		}
	})

	t.Run("shorter", func(t *testing.T) {
		tree := newDiskTree()
		defer tree.Close()

		check(t, tree.Set(key, val(200, 'a')))
		size := diskSize(tree)

		check(t, tree.Set(key, val(100, 'b'))) // shorter
		if got := diskSize(tree); got != size {
			t.Fatalf("shorter overwrite grew disk: %d -> %d", size, got)
		}

		check(t, tree.Set(key, val(1, 'c'))) // much shorter
		if got := diskSize(tree); got != size {
			t.Fatalf("much shorter overwrite grew disk: %d -> %d", size, got)
		}
	})

	t.Run("longer", func(t *testing.T) {
		tree := newDiskTree()
		defer tree.Close()

		check(t, tree.Set(key, val(100, 'a')))
		size := diskSize(tree)

		check(t, tree.Set(key, val(102, 'b'))) // two bytes longer
		if got := diskSize(tree); got <= size {
			t.Fatalf("longer overwrite did not grow disk: %d -> %d", size, got)
		}
	})

	t.Run("shrink_restore", func(t *testing.T) {
		tree := newDiskTree()
		defer tree.Close()

		N := 200
		check(t, tree.Set(key, val(N, 'a')))
		size := diskSize(tree)

		check(t, tree.Set(key, val(1, 'b'))) // shrink to 1 byte
		if got := diskSize(tree); got != size {
			t.Fatalf("shrink grew disk: %d -> %d", size, got)
		}

		check(t, tree.Set(key, val(N, 'c'))) // restore to N bytes
		if got := diskSize(tree); got != size {
			t.Fatalf("restore to original size grew disk: %d -> %d", size, got)
		}

		check(t, tree.Set(key, val(N+1, 'd'))) // N+1 should grow
		if got := diskSize(tree); got <= size {
			t.Fatalf("N+1 overwrite did not grow disk: %d -> %d", size, got)
		}
	})

	t.Run("shrink_restore_multiple", func(t *testing.T) {
		tree := newDiskTree()
		defer tree.Close()

		N := 150
		check(t, tree.Set(key, val(N, 'a')))
		size := diskSize(tree)

		// Toggle between small and original size repeatedly.
		for i := range 5 {
			check(t, tree.Set(key, val(1, byte('b'+i))))
			if got := diskSize(tree); got != size {
				t.Fatalf("iteration %d: shrink grew disk: %d -> %d", i, size, got)
			}
			check(t, tree.Set(key, val(N, byte('g'+i))))
			if got := diskSize(tree); got != size {
				t.Fatalf("iteration %d: restore grew disk: %d -> %d", i, size, got)
			}
		}

		// Only N+1 should grow.
		check(t, tree.Set(key, val(N+1, 'z')))
		if got := diskSize(tree); got <= size {
			t.Fatalf("N+1 overwrite did not grow disk: %d -> %d", size, got)
		}
	})
}

func TestCorruptNodePointersAndOpenAlignment(t *testing.T) {
	newTwoKeyTree := func(t *testing.T) (*diskTree, *[3]memFile) {
		t.Helper()
		var files [3]memFile
		tr, err := New(&files[0], &files[1], &files[2])
		check(t, err)
		check(t, tr.Set(Key("a"), Val("va")))
		check(t, tr.Set(Key("z"), Val("vz")))
		_, err = tr.Snap(1)
		check(t, err)
		check(t, tr.Sync())
		return tr.(*diskTree), &files
	}

	// Corrupt child pointer (zero, misaligned, or self-cycle) must return
	// errCorrupt across all operations instead of panicking, hanging, or
	// silently returning wrong results.
	for _, tc := range []struct {
		name    string
		key     Key
		corrupt func(t *testing.T, dt *diskTree)
	}{
		{
			name: "zero_child",
			key:  Key("z"),
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, 0))
			},
		},
		{
			name: "misaligned_header_child",
			key:  Key("z"),
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, 2))
			},
		},
		{
			name: "misaligned_node_child",
			key:  Key("z"),
			corrupt: func(t *testing.T, dt *diskTree) {
				// Add a 3rd key so len(t.mem) == hdrSize+2*nodeSize and
				// hdrSize+2 passes addrToMem while violating node alignment.
				check(t, dt.Set(Key("m"), Val("vm")))
				_, err := dt.Snap(1)
				check(t, err)
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, hdrSize+2))
			},
		},
		{
			name: "cyclic_left_child",
			key:  Key("a"),
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeLeft, addr(root)))
			},
		},
		{
			name: "cyclic_right_child",
			key:  Key("z"),
			corrupt: func(t *testing.T, dt *diskTree) {
				root := dt.hdr().root()
				check(t, dt.setAddrAt(root.addr()+nodeRight, addr(root)))
			},
		},
	} {
		for _, op := range []string{"Snap", "Set", "Predict", "Path", "PathSib", "Scan", "ScanPrefix"} {
			t.Run(tc.name+"/"+op, func(t *testing.T) {
				dt, _ := newTwoKeyTree(t)
				defer dt.Close()
				tc.corrupt(t, dt)

				var err error
				switch op {
				case "Snap":
					check(t, dt.hdr().setDirty(dt, true))
					root, rerr := dt.node(dt.hdr().root().addr())
					check(t, rerr)
					check(t, root.setDirty(dt, true))
					_, err = dt.Snap(2)
				case "Set":
					err = dt.Set(tc.key, Val("v2"))
				case "Predict":
					_, err = dt.Predict([]KeyVal{{Key: tc.key, Val: Val("v2")}})
				case "Path":
					_, err = dt.Path(tc.key)
				case "PathSib":
					if tc.name == "cyclic_left_child" || tc.name == "cyclic_right_child" {
						return // sibling hash reads cached ihash without descending
					}
					_, err = dt.Path(Key("a"))
				case "Scan":
					for _, serr := range dt.Scan(nil) {
						if serr != nil {
							err = serr
							break
						}
					}
				case "ScanPrefix":
					for _, serr := range dt.Scan(tc.key) {
						if serr != nil {
							err = serr
							break
						}
					}
				}
				if err != errCorrupt {
					t.Fatalf("%s/%s: err = %v, want errCorrupt", tc.name, op, err)
				}
			})
		}
	}

	t.Run("dirty_header_nil_root", func(t *testing.T) {
		var files [3]memFile
		tr, err := New(&files[0], &files[1], &files[2])
		check(t, err)
		defer tr.Close()
		dt := tr.(*diskTree)
		check(t, dt.hdr().setDirty(dt, true))
		if _, err := dt.Snap(1); err != errCorrupt {
			t.Fatalf("Snap(dirty=true, root=0) = %v, want errCorrupt", err)
		}
	})

	t.Run("open_odd_disk_size", func(t *testing.T) {
		dt, files := newTwoKeyTree(t)
		check(t, dt.pmem.WriteDisk([]byte{0}, dt.pmem.DiskSize()))
		check(t, dt.Close())
		if _, err := New(&files[0], &files[1], &files[2]); err != errCorrupt {
			t.Fatalf("Open(odd DiskSize) = %v, want errCorrupt", err)
		}
	})

	t.Run("open_truncated_mem", func(t *testing.T) {
		var files [3]memFile
		m, err := pmem.Create("mpt tree v3\n", &files[0], &files[1], &files[2])
		check(t, err)
		check(t, m.Release())
		check(t, m.UnsafeUnmap())
		if _, err := New(&files[0], &files[1], &files[2]); err != errCorrupt {
			t.Fatalf("Open(truncated mem) = %v, want errCorrupt", err)
		}
	})

	t.Run("open_misaligned_mem_size", func(t *testing.T) {
		dt, files := newTwoKeyTree(t)
		_, err := dt.pmem.Expand(len(dt.mem) + 2)
		check(t, err)
		check(t, dt.Close())
		if _, err := New(&files[0], &files[1], &files[2]); err != errCorrupt {
			t.Fatalf("Open(misaligned mem) = %v, want errCorrupt", err)
		}
	})
}

func TestLoadLeafCorruptTotal(t *testing.T) {
	for _, badTotal := range []byte{0, 1} {
		t.Run(fmt.Sprintf("total=%d", badTotal), func(t *testing.T) {
			var files [3]memFile
			tr, err := New(&files[0], &files[1], &files[2])
			check(t, err)
			defer tr.Close()

			check(t, tr.Set(Key("k"), Val("v")))
			check(t, tr.Sync())

			dt := tr.(*diskTree)
			// Corrupt the 2-byte big-endian total header at offset 0 of the leaf record.
			check(t, dt.pmem.WriteDisk([]byte{0, badTotal}, 0))

			if _, _, _, err := loadLeaf(dt, 0, true); err != errCorrupt {
				t.Fatalf("total=%d: loadLeaf err = %v, want errCorrupt", badTotal, err)
			}
		})
	}
}
