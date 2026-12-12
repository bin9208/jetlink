import Foundation

/// Whether the connected comma is driving on NOO (carrot's Navigate On
/// Openpilot): a navigation graph such as N16 is loaded and the comma's
/// frames carry a maneuver ahead in its `navigation` input. Without a route
/// the comma sends that input as zeros, and turns are left to carrot's ATC.
public struct NooStatus: Codable, Sendable, Equatable {
  /// The loaded graph takes navigation inputs.
  public let model: Bool
  /// A frame in the last `NooStatus.hold` seconds carried a maneuver.
  public let active: Bool
  /// That maneuver as a Valhalla command (the one-hot's index), and how far.
  public let command: Int?
  public let distanceM: Double?
  /// The loaded graph's route forecast (its `intent` output), if it has one.
  public let intent: IntentForecast?

  /// A route's input can drop out between two maneuvers for a frame or two;
  /// the badge should not blink with it.
  public static let hold: TimeInterval = 3

  public init(model: Bool, active: Bool, command: Int? = nil, distanceM: Double? = nil, intent: IntentForecast? = nil) {
    self.model = model
    self.active = active
    self.command = command
    self.distanceM = distanceM
    self.intent = intent
  }

  /// The `navigation` floats of one frame: the first slot of the one-hot
  /// that is set, and the last float's distance in hundreds of metres.
  public static func maneuver(_ floats: UnsafeBufferPointer<Float>) -> (command: Int, distanceM: Double)? {
    guard floats.count >= 2 else { return nil }
    // The NOO input v0 (NavModelCommand 2): route points, a one-hot at 16-23,
    // its distance at 24, and 1 in the last float.
    if floats.count == 47, floats[46] == 1, floats[16..<24].reduce(0, +) == 1 {
      let commands = [0, 15, 10, 24, 23, 12, 26, 0]
      let turn = (0..<8).first { floats[16 + $0] == 1 } ?? 0
      guard commands[turn] != 0 else { return nil }
      return (commands[turn], Double(max(0, floats[24])) * 100)
    }
    let distance = Double(floats[floats.count - 1]) * 100
    for index in 0..<(floats.count - 1) where floats[index] > 0.5 {
      return (index, distance.isFinite ? max(0, distance) : 0)
    }
    return nil
  }
}

/// What a graph with an `intent` output forecasts on the last frame: where the
/// car goes over the next metres of road, from the two cameras and the route.
/// A graph with the steering assist (`assistCount` floats) also raises its own
/// steering output toward this path in a turn on the route, and says by how much.
public struct IntentForecast: Codable, Sendable, Equatable {
  /// Metres to the left 20 and 30 m of travel ahead, and the heading change
  /// there in degrees, left positive.
  public let leftNearM: Double
  public let leftFarM: Double
  public let headingDeg: Double
  /// The car's speed as the cameras see it, km/h.
  public let speedKph: Double
  /// The route replaced the camera-only path on this frame.
  public let routed: Bool
  /// The curvature (1/m) the graph added to its steering this frame; nil for
  /// a graph that only shows the forecast.
  public let assist: Double?

  public static let count = 64
  /// `count`, then the added curvature.
  public static let assistCount = 65

  /// `intent`'s floats: 8 x (x, y, heading) each 5 m, 8 x (x, y, heading,
  /// speed) each 0.5 s, diverges, retimed, selected, arc weight, then the
  /// speed, yaw rate and navigation lag the graph worked out for itself.
  public init?(_ values: [Float]) {
    guard values.count == Self.count || values.count == Self.assistCount, values.allSatisfy(\.isFinite) else { return nil }
    leftNearM = Double(values[3 * 3 + 1])
    leftFarM = Double(values[5 * 3 + 1])
    headingDeg = Double(values[5 * 3 + 2]) * 180 / .pi
    speedKph = Double(values[60]) * 3.6
    routed = values[56] > 0.5
    assist = values.count == Self.assistCount ? Double(abs(values[64])) : nil
  }
}
