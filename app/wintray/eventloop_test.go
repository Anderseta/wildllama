//go:build windows

package wintray

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

type lifecycleApp struct {
	running      bool
	onboarding   bool
	runPath      string
	showCall     bool
	terminations int
	url          string
}

func (a *lifecycleApp) UIRun(path string)          { a.runPath = path }
func (a *lifecycleApp) UIShow()                    { a.showCall = true }
func (a *lifecycleApp) UITerminate()               { a.terminations++ }
func (a *lifecycleApp) HandleURLScheme(url string) { a.url = url }
func (a *lifecycleApp) UIRunning() bool            { return a.running }
func (a *lifecycleApp) UIOnboarding() bool         { return a.onboarding }
func (a *lifecycleApp) Quit()                      {}
func (a *lifecycleApp) DoUpdate()                  {}

func TestTrayDrainsWebviewQuitUntilDestroyed(t *testing.T) {
	app := &lifecycleApp{running: true}
	tray := &winTray{app: app}
	if !tray.drainWebviewQuit(false) || !tray.drainWebviewQuit(true) || app.terminations != 1 {
		t.Fatal("duplicate webview quits should terminate the UI once")
	}
	tray.destroyed = true
	if tray.drainWebviewQuit(true) || tray.drainWebviewQuit(false) || (&winTray{}).drainWebviewQuit(false) {
		t.Fatal("destroyed tray would wait for another window message")
	}
}

func TestPostedUIPathsAreOwnedUntilDispatch(t *testing.T) {
	app := &lifecycleApp{}
	tray := &winTray{app: app}
	var ids [64]uintptr
	var wg sync.WaitGroup
	for i := range ids {
		wg.Go(func() { ids[i] = tray.requests.add(fmt.Sprintf("/edição/%d", i)) })
	}
	wg.Wait()
	runtime.GC()
	for i, id := range ids {
		for once := range 2 {
			app.runPath = ""
			tray.wndProc(0, uint32(UI_REQUEST_MSG_ID), id, 0)
			if once == 0 && app.runPath != fmt.Sprintf("/edição/%d", i) || once == 1 && app.runPath != "" {
				t.Fatalf("dispatch %d/%d got %q", id, once, app.runPath)
			}
		}
	}
	unhandled := tray.requests.add("/unused")
	tray.requests.close()
	if _, ok := tray.requests.take(unhandled); ok || tray.requests.add("/closed") != 0 {
		t.Fatal("requests retained after tray close")
	}
}

func TestURLMessageOwnershipAndBounds(t *testing.T) {
	if CheckAndSendToExistingInstance("") || CheckAndSendToExistingInstance(strings.Repeat("x", maxURLMessageBytes+1)) {
		t.Fatal("invalid address sent")
	}
	const url = "ollama://connect/edição"
	app := &lifecycleApp{}
	tray := &winTray{app: app}
	data := []byte(url)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&data[0])
	msg := COPYDATASTRUCT{DwData: 1, CbData: uint32(len(data)), LpData: uintptr(unsafe.Pointer(&data[0]))}
	pin.Pin(&msg)
	dispatch := func() uintptr { return tray.wndProc(0, WM_COPYDATA, 0, uintptr(unsafe.Pointer(&msg))) }
	if dispatch() != 1 {
		t.Fatal("valid URL not accepted")
	}
	clear(data)
	if app.url != url {
		t.Fatal("URL handler borrowed the sender's buffer")
	}
	msg.CbData = maxURLMessageBytes + 1
	if dispatch() != 0 {
		t.Fatal("oversized URL accepted")
	}
	msg.CbData = 0
	if dispatch() != 0 {
		t.Fatal("empty URL accepted")
	}
	msg.CbData, msg.LpData = 5, 0
	if dispatch() != 0 || tray.wndProc(0, WM_COPYDATA, 0, 0) != 0 {
		t.Fatal("missing URL accepted")
	}
}

func TestFocusUICreatesOrShowsWindow(t *testing.T) {
	tests := []struct {
		name       string
		running    bool
		onboarding bool
		wantRun    string
		wantShow   bool
	}{
		{name: "creates Apps window when tray only", wantRun: "/connect"},
		{name: "routes existing window to Apps", running: true, wantRun: "/connect"},
		{name: "preserves onboarding", running: true, onboarding: true, wantShow: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			app := &lifecycleApp{running: tt.running, onboarding: tt.onboarding}
			focusUI(app)
			if app.runPath != tt.wantRun {
				t.Errorf("run path = %q, want %q", app.runPath, tt.wantRun)
			}
			if app.showCall != tt.wantShow {
				t.Errorf("show called = %v, want %v", app.showCall, tt.wantShow)
			}
		})
	}
}
