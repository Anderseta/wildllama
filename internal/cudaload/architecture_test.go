package cudaload

import "testing"

func TestHasNativeTarget(t *testing.T) {
	for _, tc := range []struct {
		targets      string
		major, minor int
		want         bool
	}{
		{"61-real;120a", 6, 1, true}, {"61-virtual", 6, 1, false}, {"60;70", 6, 1, false},
		{" 61 ; 120a-real ", 12, 0, true}, {"61", 0, 0, false}, {"61", 6, 11, false},
	} {
		if HasNativeTarget(tc.targets, tc.major, tc.minor) != tc.want {
			t.Errorf("native %q %d.%d want %t", tc.targets, tc.major, tc.minor, tc.want)
		}
	}
}

func TestArchitectureCompatible(t *testing.T) {
	for _, tc := range []struct {
		targets      string
		major, minor int
		want, known  bool
	}{
		{"", 6, 1, false, false},
		{"native", 6, 1, false, false},
		{"native;120a", 6, 1, false, false},
		{"61", 0, 0, false, false},
		{"120a", 6, 1, false, true},
		{"120a", 12, 0, true, true},
		{"120a-virtual", 12, 1, false, true},
		{"61-real; 120a", 6, 1, true, true},
		{"60-real", 6, 1, true, true},
		{"61-real", 7, 5, false, true},
		{"75-virtual", 6, 1, false, true},
		{"75-virtual", 8, 9, true, true},
		{"61", 8, 9, true, true},
		{"80-real;89-real", 8, 6, true, true},
		{"89-real;XX", 8, 6, false, false},
	} {
		got, known := ArchitectureCompatible(tc.targets, tc.major, tc.minor)
		if got != tc.want || known != tc.known {
			t.Errorf("targets %q device %d.%d got (%t, %t); want (%t, %t)", tc.targets, tc.major, tc.minor, got, known, tc.want, tc.known)
		}
	}
}
