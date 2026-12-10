import Foundation

/// Carrot's cluster HUD on a host that drives its own TURZX panel (the
/// Android app): the comma sends a display snapshot (HUD_SNAPSHOT, 0x4000)
/// each inference window to a peer whose hello reply says `carrot_hud_v1`,
/// and stops sending it to a panel that is not drawing (`carrot_hud_connected`
/// in this host's telemetry).
///
/// The session hands each snapshot over without a reply; the app takes the
/// newest one when it draws, so a slow panel only skips snapshots.
public final class HudInbox: @unchecked Sendable {
  /// The comma's bound on one snapshot (`hud::snapshot::MAX_SNAPSHOT`).
  public static let maxSnapshot = 96 * 1024
  /// A panel that said it drew within this long counts as connected.
  static let panelFresh: TimeInterval = 3

  private let condition = NSCondition()
  private var latest = Data()
  private var version = 0
  private var panelAt = -TimeInterval.infinity
  private var closed = false

  public init() {}

  /// One snapshot from the session thread: its number since this inbox
  /// started, or nil for an oversized one, which is dropped.
  @discardableResult
  func offer(_ payload: UnsafeRawBufferPointer) -> Int? {
    guard payload.count <= HudInbox.maxSnapshot else { return nil }
    let data = Data(payload)
    condition.lock()
    latest = data
    version += 1
    let number = version
    condition.broadcast()
    condition.unlock()
    return number
  }

  /// The newest snapshot once its version passes `after`, or nil after
  /// `timeout` seconds.
  public func take(after: Int, timeout: TimeInterval) -> (version: Int, payload: Data)? {
    let deadline = Date().addingTimeInterval(timeout)
    condition.lock()
    defer { condition.unlock() }
    while version <= after && !closed {
      if !condition.wait(until: deadline) { break }
    }
    return version > after ? (version, latest) : nil
  }

  /// The app's panel drew a driving frame (true) or stopped (false).
  public func panel(_ drawing: Bool) {
    condition.lock()
    panelAt = drawing ? ProcessInfo.processInfo.systemUptime : -TimeInterval.infinity
    condition.unlock()
  }

  /// `carrot_hud_connected` for this host's telemetry.
  public var panelConnected: Bool {
    condition.lock()
    defer { condition.unlock() }
    return ProcessInfo.processInfo.systemUptime - panelAt < HudInbox.panelFresh
  }

  /// Wakes a waiting `take` for good.
  public func close() {
    condition.lock()
    closed = true
    condition.broadcast()
    condition.unlock()
  }
}
