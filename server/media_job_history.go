package server

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"os"
)

// A single H3 storyboard may be 256 KiB, and paused jobs are retained
// independently of the normal history cap. Encode each record separately
// so temporary JSON storage scales with the largest job, not the full queue.
func writeMediaJobs(path string, jobs []*imageJob) error {
	if err := imageWriteAllowed(path); err != nil {
		return err
	}
	return writeMediaTemp(path, func(f *os.File) error {
		if jobs == nil {
			_, err := f.WriteString("null")
			return err
		}
		out := bufio.NewWriterSize(f, 32<<10)
		if err := out.WriteByte('['); err != nil {
			return err
		}
		enc := json.NewEncoder(videoJSONWriter{out})
		for i, job := range jobs {
			if i > 0 {
				if _, err := out.WriteString(",\n"); err != nil {
					return err
				}
			}
			if err := enc.Encode(job); err != nil {
				return err
			}
		}
		if err := out.WriteByte(']'); err != nil {
			return err
		}
		return out.Flush()
	})
}

// Accept old indented files and null entries. Validation is all-or-nothing:
// a truncated suffix or appended value must not publish a partial queue.
func decodeMediaJobs(r io.Reader) ([]*imageJob, error) {
	dec := json.NewDecoder(r)
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	var jobs []*imageJob
	if tok != nil {
		if tok != json.Delim('[') {
			return nil, errors.New("expected a job array")
		}
		jobs = make([]*imageJob, 0)
		for dec.More() {
			var job *imageJob
			if err := dec.Decode(&job); err != nil {
				return nil, err
			}
			jobs = append(jobs, job)
		}
		end, err := dec.Token()
		if err != nil {
			return nil, err
		}
		if end != json.Delim(']') {
			return nil, errors.New("incomplete job array")
		}
	}
	if _, err := dec.Token(); err != io.EOF {
		if err != nil {
			return nil, err
		}
		return nil, errors.New("unexpected data after media job history")
	}
	return jobs, nil
}
