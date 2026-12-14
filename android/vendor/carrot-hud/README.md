# Carrot cluster HUD for the TURZX panel

The comma's own cluster renderer (openpilot-rust `crates/cluster`), built for
Android, so the app draws the same driving screen the comma's ClusterHud
draws, from the display snapshots the comma sends over the link
(HUD_SNAPSHOT 0x4000, `HudInbox`).

| File | What |
| --- | --- |
| `jniLibs/arm64-v8a/libcarrot_hud.so` | `crates/cluster-phone`: `RemoteHud` behind JNI for `io.zoompilot.jetlink.hud.ClusterNative` |
| `jniLibs/arm64-v8a/libopenpilot-raylib.so` | raylib 6.0 with an EGL pbuffer platform (`rust/tools/android/raylib`); the renderer opens it by name |
| `assets/cluster/openpilot/...` | the fonts, icons and 3D cars (driving view, P/R screens) the renderer reads under its root |

`SOURCE` names the openpilot-rust commit and NDK; `SHA256SUMS` the files.
Rebuild with openpilot-rust's `rust/tools/android/carrot-hud/package.sh OUT`
and copy OUT here. libcarrot_hud.so needs `libc++_shared.so`, which the
Swift build already packages.

The app extracts `assets/cluster` to its files directory once per app
version (`ClusterScreen`), because the renderer reads plain files.
