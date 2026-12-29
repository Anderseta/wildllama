//go:build windows

package wintray

import (
	"runtime"
	"slices"
	"testing"

	"golang.org/x/sys/windows"
)

func TestNotificationTextReservesTerminator(t *testing.T) {
	var text [3]uint16
	if err := notificationText(text[:], "🌱"); err != nil || windows.UTF16ToString(text[:]) != "🌱" {
		t.Fatalf("invalid notification %v: %v", text, err)
	}
	for _, value := range []string{"🌱a", "abc", "a\x00"} {
		if err := notificationText(text[:], value); err == nil {
			t.Fatalf("accepted invalid notification %q", value)
		}
	}
	if err := (&winTray{}).DisplayFirstUseNotification(); err == nil {
		t.Fatal("notification on closed tray")
	}
}

func TestMenuRetryUpdatesInPlace(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	tray := &winTray{menus: make(map[uint32]windows.Handle), visibleItems: make(map[uint32][]uint32)}
	if err := tray.createMenu(); err != nil {
		t.Fatal(err)
	}
	h := uintptr(tray.menus[0])
	defer u32.NewProc("DestroyMenu").Call(h)

	for i := range 3 {
		if err := tray.addOrUpdateMenuItem(3, 0, "Configurações", i == 0); err != nil {
			t.Fatal(err)
		}
		if err := tray.addSeparatorMenuItem(2, 0); err != nil {
			t.Fatal(err)
		}
		if err := tray.addOrUpdateMenuItem(1, 0, "Início", false); err != nil {
			t.Fatal(err)
		}
	}
	if n, _, _ := u32.NewProc("GetMenuItemCount").Call(h); n != 3 {
		t.Errorf("expected three entries after retry, got %d", n)
	}
	if got := tray.visibleItems[0]; !slices.Equal(got, []uint32{1, 2, 3}) {
		t.Errorf("visible items = %v", got)
	}
	if err := tray.addSeparatorMenuItem(4, 55); err == nil || len(tray.visibleItems[55]) != 0 {
		t.Errorf("invalid menu retained a separator: err=%v items=%v", err, tray.visibleItems[55])
	}
}
