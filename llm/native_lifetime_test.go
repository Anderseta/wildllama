package llm

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestNativeLifetimeStopsAuxiliaryIO(t *testing.T) {
	for _, phase := range []string{"sending", "receiving", "successful-exit", "health", "late-request", "restore"} {
		t.Run(phase, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r := &llamaServerRunner{}
				r.pending, r.cancelPending = context.WithCancel(t.Context())
				defer r.cancelPending()
				held := &stalledStreamBody{cancel: r.cancelPending, closed: make(chan struct{})}
				r.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
					switch phase {
					case "late-request":
						t.Error("sent a prepared request after its child exited")
					case "sending":
						r.cancelPending()
						<-req.Context().Done()
						return nil, req.Context().Err()
					case "receiving", "health", "restore":
						return &http.Response{StatusCode: 200, Body: held}, nil
					case "successful-exit":
						r.cancelPending()
					}
					return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"tokens":[1]}`))}, nil
				})}
				ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
				defer cancel()
				start := time.Now()
				var err error
				switch phase {
				case "health":
					err = r.Ping(ctx)
				case "restore":
					r.launch.handoff = &imageHandoffConfig{}
					_, err = r.handoffAction(ctx, "restore")
				case "late-request":
					req, createErr := r.newNativePost(ctx, "/tokenize", nil)
					if createErr != nil {
						t.Fatal(createErr)
					}
					r.cancelPending()
					r.pending, r.cancelPending = context.WithCancel(t.Context())
					defer r.cancelPending()
					res, sendErr := r.doNative(req)
					if res != nil {
						res.Body.Close()
					}
					err = sendErr
				default:
					_, err = r.Tokenize(ctx, "hello")
				}
				if !errors.Is(err, errRunnerClosed) || time.Since(start) != 0 || ctx.Err() != nil {
					t.Fatalf("caller waited %v, got %v", time.Since(start), err)
				}
			})
		})
	}
}

func TestNativeLifetimeKeepsStartupDiagnostic(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &llamaServerRunner{done: make(chan struct{})}
		r.pending, r.cancelPending = context.WithCancel(t.Context())
		defer r.cancelPending()
		failure := errors.New("CUDA error: shared object initialization failed")
		r.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
			r.cancelPending()
			go func() {
				time.Sleep(time.Millisecond)
				r.doneErr = failure
				close(r.done)
			}()
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"status":"ok"}`))}, nil
		})}
		if err := r.WaitUntilRunning(t.Context()); !errors.Is(err, failure) {
			t.Fatalf("lost startup failure: %v", err)
		}
	})
}

func TestNativeLifetimeDrainsCapturedSave(t *testing.T) {
	r := &llamaServerRunner{}
	r.launch.handoff = &imageHandoffConfig{}
	r.pending, r.cancelPending = context.WithCancel(t.Context())
	defer r.cancelPending()
	r.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		r.cancelPending()
		return &http.Response{
			StatusCode: 200,
			Header:     http.Header{"X-Wildllama-Checkpoint-Captured": {"1"}},
			Body:       io.NopCloser(strings.NewReader(`{"n_written":512}`)),
		}, nil
	})}
	save := &checkpointWrite{captured: make(chan struct{})}
	n, err := r.handoffActionWithBase(t.Context(), "save", 1024, "", 0, save)
	if err != nil || n != 512 {
		t.Fatalf("save returned %d, %v", n, err)
	}
	select {
	case <-save.captured:
	default:
		t.Fatal("did not publish frozen checkpoint")
	}
}
