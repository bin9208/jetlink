import Foundation
import JetlinkKit
import JetlinkTestSupport
import Testing

@testable import JetlinkServer

/// Graph inputs beyond the ones a layout consumes itself, behavior_cond in
/// comma's behavior-conditioned models: staged from the floats after the
/// three scalars, or the model refused rather than run on zeros.
@Suite("Extra inputs")
struct ExtraInputTests {
  /// Cinque Terre V3's layout, shrunk, with `extra` beside its inputs.
  static func spec(_ extra: [NamedShape] = [NamedShape("behavior_cond", [1, 1])]) -> ModelSpec {
    let inputs = [
      NamedShape("new_img", [2, 6, 8, 16]), NamedShape("desire", [8]), NamedShape("traffic_convention", [1, 2]),
      NamedShape("action_t", [1, 2]), NamedShape("state_feat_q", [4, 1, 16]),
    ]
    return ModelSpec(
      sha256: String(repeating: "c", count: 64), nbytes: 1, frameSkip: 4, inputShapes: inputs + extra,
      outputShapes: [NamedShape("outputs", [1, 64]), NamedShape("next_state_feat_q", [4, 1, 16])],
      outputSlices: [NamedSlice("hidden_state", 32..<48)], checkpoint: nil)
  }

  static func engine(_ spec: ModelSpec, types: [String: ElementType] = [:]) -> StagingEngine {
    StagingEngine(spec.inputShapes.map { TensorSpec(name: $0.name, type: types[$0.name] ?? ($0.name == "new_img" ? .uint8 : .float), shape: $0.shape) })
  }

  @Test("An input neither layout consumes rides after the three scalars, in name order")
  func layout() {
    let spec = Self.spec([NamedShape("behavior_cond", [1, 1]), NamedShape("alpha", [3])])
    #expect(spec.extraInputs == ["alpha", "behavior_cond"])
    #expect(spec.packedLayout.map(\.name) == ["desire", "traffic_convention", "action_t", "alpha", "behavior_cond"])
    #expect(spec.packedLayout.last!.range == 15..<16)
    #expect(spec.packedCount == 16)
    #expect(spec.dictionary()["extra_inputs"] as? [String] == ["alpha", "behavior_cond"])
    // the state queue is the graph's own, not an extra input
    #expect(!spec.extraInputs.contains("state_feat_q"))
    #expect(Self.spec([]).extraInputs.isEmpty)
  }

  @Test("A stateful graph stages its extra input from the request", arguments: [ElementType.float, .float16])
  func stages(type: ElementType) throws {
    let spec = Self.spec()
    let engine = Self.engine(spec, types: ["behavior_cond": type])
    let staging = try Staging.forModel(spec, engine: engine)
    let image = [UInt8](repeating: 7, count: spec.warpedBytes)
    var packed = [Float](repeating: 0, count: spec.packedCount)
    packed[12] = 0.75
    try image.withUnsafeBytes { frame in
      try packed.withUnsafeBytes { try staging.stage(warped: frame.baseAddress!, packed: $0.baseAddress!) }
    }
    let staged = engine.hostInput("behavior_cond")!
    let value = type == .float ? staged.load(as: Float.self) : Float(Float16(bitPattern: staged.load(as: UInt16.self)))
    #expect(value == 0.75)
  }

  @Test("A queued graph stages its extra input too")
  func queued() throws {
    let fixture = try StagingCase(frameSkip: 4)
    let base = fixture.spec
    let spec = ModelSpec(
      sha256: base.sha256, nbytes: base.nbytes, frameSkip: 4, inputShapes: base.inputShapes + [NamedShape("behavior_cond", [1, 1])],
      outputShapes: base.outputShapes, outputSlices: base.outputSlices, checkpoint: nil)
    let engine = StagingEngine(fixture.inputs + [TensorSpec(name: "behavior_cond", type: .float16, shape: [1, 1])])
    let staging = try Staging.forModel(spec, engine: engine)
    let image = [UInt8](repeating: 0, count: spec.warpedBytes)
    var packed = [Float](repeating: 0, count: spec.packedCount)
    packed[spec.packedLayout.last!.range.lowerBound] = -1.5
    try image.withUnsafeBytes { frame in
      try packed.withUnsafeBytes { try staging.stage(warped: frame.baseAddress!, packed: $0.baseAddress!) }
    }
    #expect(Float(Float16(bitPattern: engine.hostInput("behavior_cond")!.load(as: UInt16.self))) == -1.5)
  }

  @Test("An extra input that is not a few floats is refused at load")
  func refuses() {
    // a camera frame where conditioning would be: far more than conditioning
    let big = Self.spec([NamedShape("full_frame", [1, 3, 1208, 1928])])
    #expect(big.oversizedInputs == ["full_frame"])
    #expect(throws: StagingError.self) { try Staging.forModel(big, engine: Self.engine(big)) }
    // a few values, but not floats
    let spec = Self.spec()
    #expect(throws: StagingError.self) { try Staging.forModel(spec, engine: Self.engine(spec, types: ["behavior_cond": .uint8])) }
    // at the limit is still conditioning
    let edge = Self.spec([NamedShape("edge", [ModelConstants.maxExtraElements])])
    #expect(edge.oversizedInputs.isEmpty)
    #expect(Self.spec([NamedShape("edge", [ModelConstants.maxExtraElements + 1])]).oversizedInputs == ["edge"])
  }

  @Test("A navigation graph's maneuver floats stay right after the scalars, the extra input after them")
  func navigation() {
    let n16 = [NamedShape("nav_map", [1, 1, 256, 256]), NamedShape("navigation", [1, 47])]
    let plain = Self.spec(n16)
    #expect(plain.extraInputs.isEmpty && plain.oversizedInputs.isEmpty)
    #expect(plain.packedCount == 59)
    let both = Self.spec(n16 + [NamedShape("behavior_cond", [1, 1])])
    #expect(both.extraInputs == ["behavior_cond"])
    #expect(both.packedLayout.map(\.name) == ["desire", "traffic_convention", "action_t", "navigation", "behavior_cond"])
    #expect(both.packedLayout.last!.range == 59..<60)
    // a camera no comma sends yet is nobody's extra input
    #expect(Self.spec([NamedShape("fvw_img", [1, 3, 544, 960])]).oversizedInputs.isEmpty)
  }

  @Test("Only a model with extra inputs names them to the comma, with the values it knows")
  func wire() {
    // an older comma compares the spec of every other model as it was
    let plain = Self.spec([]).wireDictionary(values: ["behavior_cond": 1])
    #expect(plain["extra_inputs"] == nil && plain["extra_input_values"] == nil)
    let spec = Self.spec([NamedShape("behavior_cond", [1, 1]), NamedShape("alpha", [2])])
    let told = spec.wireDictionary(values: ["behavior_cond": 1, "stranger": 3])
    #expect(told["extra_inputs"] as? [String] == ["alpha", "behavior_cond"])
    #expect(told["extra_input_values"] as? [String: Double] == ["behavior_cond": 1])
    #expect(spec.restingPacked == [Float](repeating: 0, count: 14) + [1])
  }

  /// Bit 3 of an INFER_REQ is carrot's NAV_MAP on a navigation graph and
  /// upstream's FRAME_PRELOADED on any other: the graph decides.
  @Test("A new route map rides behind a navigation graph's request, and is not taken for a frame sent ahead")
  func routeMap() throws {
    let spec = Self.spec([
      NamedShape("nav_map", [1, 1, 16, 16]), NamedShape("navigation", [1, 47]), NamedShape("behavior_cond", [1, 1]),
    ])
    let engine = AnsweringEngine(spec)
    let tmp = try TemporaryDirectory()
    let host = EngineHost(cache: try ServerCache(root: tmp.url, backend: cpuBackend()), hooks: ServerHooks())
    host.loaded = Loaded(
      sha256: spec.sha256, spec: spec, engine: engine, staging: try Staging.forModel(spec, engine: engine), extraInputValues: ["behavior_cond": 1])
    let link = KeepingLink()
    let session = Session(transport: link, host: host)
    func handle(_ type: Wire.Msg, seq: UInt32, _ payload: Data) throws {
      try payload.withUnsafeBytes { try session.handle(Message(msgType: type.rawValue, seq: seq, flags: 0, payload: $0)) }
    }
    try handle(.engineReq, seq: 1, JSONSerialization.data(withJSONObject: ["sha256": spec.sha256, "nbytes": 1, "frame_skip": 4]))
    let response = try #require(link.last(.engineResp))
    let answer = try #require(JSONSerialization.jsonObject(with: response) as? [String: Any])
    let told = try #require(answer["spec"] as? [String: Any])
    #expect(told["extra_inputs"] as? [String] == ["behavior_cond"])
    #expect(told["extra_input_values"] as? [String: Double] == ["behavior_cond": 1])

    func request(frame: UInt32, flags: Wire.Flag, map: UInt8?) -> Data {
      var packed = [Float](repeating: 0, count: spec.packedCount)
      packed[12] = 5  // navigation's first
      packed[59] = 1  // behavior_cond
      var data = withUnsafeBytes(of: frame.littleEndian) { Data($0) }
      data.append(withUnsafeBytes(of: flags.rawValue.littleEndian) { Data($0) })
      data.append(Data(repeating: 9, count: spec.warpedBytes))
      data.append(packed.withUnsafeBytes { Data($0) })
      if let map { data.append(Data(repeating: map, count: 256)) }
      return data
    }
    func status() throws -> Wire.Status? {
      let reply = try #require(link.last(.inferResp))
      return Wire.Status(rawValue: reply.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self)) })
    }
    func staged(_ name: String, _ index: Int = 0) -> Float { engine.hostInput(name)!.load(fromByteOffset: index * 4, as: Float.self) }

    try handle(.inferReq, seq: 2, request(frame: 1, flags: .navMap, map: 200))
    #expect(try status() == .ok)
    #expect(staged("nav_map") == 200 && staged("nav_map", 255) == 200)
    #expect(staged("navigation") == 5 && staged("behavior_cond") == 1)
    #expect(engine.hostInput("new_img")!.load(as: UInt8.self) == 9)
    // without a new map the last one stays
    try handle(.inferReq, seq: 3, request(frame: 2, flags: [], map: nil))
    #expect(try status() == .ok)
    #expect(staged("nav_map") == 200)
    // and a map that is not all there is refused
    try handle(.inferReq, seq: 4, request(frame: 3, flags: .navMap, map: nil))
    #expect(try status() == .badShape)
  }
}

/// A link that keeps what the session sends down it.
private final class KeepingLink: MessageLink, @unchecked Sendable {
  private var sent: [(type: Wire.Msg, payload: Data)] = []
  var peer: String { "kept" }
  var medium: LinkMedium? { .tcp }
  var connectsOnOpen: Bool { true }
  func recv() throws -> Message { throw LinkError.closed("nothing to read") }
  func sendParts(_ type: Wire.Msg, seq: UInt32, parts: UnsafeBufferPointer<UnsafeRawBufferPointer>, flags: Wire.Flag) throws {
    sent.append((type, parts.reduce(into: Data()) { $0.append(contentsOf: $1) }))
  }
  func last(_ type: Wire.Msg) -> Data? { sent.last { $0.type == type }?.payload }
  func shutdown() {}
  func close() {}
}

/// An engine over host memory that answers zeros.
private final class AnsweringEngine: Engine {
  let inputs: [String: TensorSpec]
  let outputs: [String: TensorSpec]
  let lastGpuUs: UInt32 = 0
  private var buffers: [String: UnsafeMutableRawPointer] = [:]

  init(_ spec: ModelSpec) {
    inputs = Dictionary(
      uniqueKeysWithValues: spec.inputShapes.map { ($0.name, TensorSpec(name: $0.name, type: $0.name == "new_img" ? .uint8 : .float, shape: $0.shape)) })
    outputs = Dictionary(uniqueKeysWithValues: spec.outputShapes.map { ($0.name, TensorSpec(name: $0.name, type: .float, shape: $0.shape)) })
    for tensor in Array(inputs.values) + Array(outputs.values) {
      let buffer = UnsafeMutableRawPointer.allocate(byteCount: tensor.byteCount, alignment: 64)
      buffer.initializeMemory(as: UInt8.self, repeating: 0, count: tensor.byteCount)
      buffers[tensor.name] = buffer
    }
  }

  deinit {
    for buffer in buffers.values { buffer.deallocate() }
  }

  func hostInput(_ name: String) -> UnsafeMutableRawPointer? { buffers[name] }
  func output(_ name: String) -> UnsafeRawPointer? { buffers[name].map { UnsafeRawPointer($0) } }
  func loopState(_ pairs: [(input: String, output: String)]) throws {}
  func resetState() {}
  func run() throws {}
  func warm() throws -> String { "" }
  func close() {}
}
