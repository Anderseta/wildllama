//go:build !linux && !darwin && !windows

package imagegen

func publishOutput(staged, target string) error {
	return linkOutput(staged, target)
}
