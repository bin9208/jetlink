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
  /// Navigation media pieces (0x4001) not yet taken by the renderer.
  private var navi: [Data] = []
  private var naviBytes = 0
  /// One piece's bound: the comma's 32 KiB chunk and its header.
  public static let maxNaviPiece = 32 * 1024 + 24
  /// Pieces held for a renderer that is slow to take them (~2 s of map video).
  static let maxNaviHeld = 4 * 1024 * 1024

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

  /// One navigation media piece from the session thread. Kept only while the
  /// panel draws; the oldest go when the renderer falls behind (the renderer
  /// then waits for the map video's next keyframe). False when dropped.
  @discardableResult
  func offerNavi(_ payload: UnsafeRawBufferPointer) -> Bool {
    guard payload.count <= HudInbox.maxNaviPiece else { return false }
    let data = Data(payload)
    condition.lock()
    defer { condition.unlock() }
    guard ProcessInfo.processInfo.systemUptime - panelAt < HudInbox.panelFresh else {
      navi.removeAll()
      naviBytes = 0
      return false
    }
    while naviBytes + data.count > HudInbox.maxNaviHeld, !navi.isEmpty {
      naviBytes -= navi.removeFirst().count
    }
    navi.append(data)
    naviBytes += data.count
    return true
  }

  /// Every navigation media piece held, each as a little-endian u32 length
  /// and the piece, or nil when there is none. Does not block.
  public func takeNavi() -> Data? {
    condition.lock()
    let pieces = navi
    navi.removeAll()
    naviBytes = 0
    condition.unlock()
    guard !pieces.isEmpty else { return nil }
    var out = Data(capacity: pieces.reduce(0) { $0 + 4 + $1.count })
    for piece in pieces {
      withUnsafeBytes(of: UInt32(piece.count).littleEndian) { out.append(contentsOf: $0) }
      out.append(piece)
    }
    return out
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
