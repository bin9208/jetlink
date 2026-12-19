import Foundation
import JetlinkKit
import JetlinkONNX
import JetlinkRegistry
import JetlinkServer

/// Where onnxruntime runs a model: the sessions the graph is prepared into
/// and what runs each, CoreML's units on Apple platforms, QNN's on a
/// Snapdragon, the CPU provider anywhere. The raw value is what `--device`
/// and the apps' settings name, and the device part of the artifact's tag.
public enum OrtProfile: String, CaseIterable, Sendable {
  /// The vision trunk on the Neural Engine, everything after it on the GPU.
  case ane
  /// The `ane` cut with the policy on the Neural Engine too, and nothing on
  /// the GPU. In the iPhone app on an iPad Air (M1) with Light Speed 2, CPU
  /// keep-warm on, 3,600 real frames at 20 Hz: 25.1 ms median and 26.5 worst,
  /// against 32.2 and 44.6 for `ane` with its GPU keep-alive off, and 33.5 and
  /// 53.7 (159 frames over 46 ms) with it on.
  /// The policy's LayerNormalizations then run in the Neural Engine's fp16,
  /// which on another model took road_transform below the parity gate
  /// (docs/mac-performance.md). Light Speed 2 on that iPad passes
  /// scripts/verify_parity.py against the CPU, hidden state included, on its
  /// 32 frames and on 300 real night frames; lead_prob is closest to its bound
  /// (0.18 of 0.68), and the policy's mean errors are 1.5 to 8 times `ane`'s.
  /// Check a model's parity on this profile before driving it.
  case aneBoth = "ane-both"
  /// The whole graph on the GPU, for when something else holds the Neural Engine.
  case coreml
  /// The whole graph as one CoreML program with every compute unit allowed,
  /// prepared for the Neural Engine (the policy's norms prescaled, the vision
  /// heads in fp32): what a phone, whose GPU is far weaker than its Neural
  /// Engine, wants.
  case aneWhole = "ane-whole"
  /// The vision trunk on the Hexagon NPU in fp16, everything after it on the
  /// Adreno GPU.
  case htp
  /// The whole graph on the NPU, prepared as `ane-whole`. The NPU computes in
  /// fp16 whatever the graph says, so its fp32 heads are fp16 there too, and
  /// only the parity check can say whether that is close enough.
  case htpWhole = "htp-whole"
  /// The whole graph on the Adreno GPU.
  case gpu
  /// onnxruntime's CPU provider alone: for tests, the emulator and Linux,
  /// and nowhere near the frame budget with a real model.
  case cpu

  /// What this build's onnxruntime runs, the default first.
  public static var available: [OrtProfile] {
    #if canImport(Metal)
      [.ane, .aneBoth, .aneWhole, .coreml, .cpu]
    #elseif os(Android)
      [.htp, .htpWhole, .gpu, .cpu]
    #else
      [.cpu]
    #endif
  }

  /// (session name, unit) in run order.
  var sessions: [(name: String, unit: OrtUnit)] {
    switch self {
    case .ane: [("vision", .coreML("CPUAndNeuralEngine")), ("policy", .coreML("CPUAndGPU"))]
    case .aneBoth: [("vision", .coreML("CPUAndNeuralEngine")), ("policy", .coreML("CPUAndNeuralEngine"))]
    case .coreml: [("model", .coreML("CPUAndGPU"))]
    case .aneWhole: [("model", .coreML("ALL"))]
    case .htp: [("vision", .htp), ("policy", .qnnGPU)]
    case .htpWhole: [("model", .htp)]
    case .gpu: [("model", .qnnGPU)]
    case .cpu: [("model", .cpu)]
    }
  }

  /// How the preparation lays the graph out for those sessions. On Android
  /// the CPU's is the graph without CoreML's rewrites: onnxruntime's Android
  /// build runs the rewritten fp16 Gemm on one thread, a hundred times slower
  /// than the MatMul it replaces. Apple's build runs it as fast, and the
  /// goldens hold the Mac's CPU to Python's outputs bit for bit.
  var layout: CoreMLPreparation.Layout {
    switch self {
    case .ane, .aneBoth, .htp: .split
    case .aneWhole: .aneWhole
    case .htpWhole: .hexagonWhole
    case .coreml, .gpu: .whole
    case .cpu:
      #if os(Android)
        .plain
      #else
        .whole
      #endif
    }
  }

  /// Whether the policy runs on the Neural Engine, and so needs the rewrites
  /// its compiler takes (CoreMLPreparation, step 6a).
  var policyOnNeuralEngine: Bool {
    self == .aneBoth || self == .aneWhole
  }

  /// Whether the policy's LayerNormalizations are prescaled for fp16 beyond
  /// the `ane-whole` layout, which always has them: `htp`'s policy runs on
  /// the GPU.
  var prescaleLayerNorm: Bool { self == .htp }

  /// The most weight bytes one piece of the vision trunk may hold, where the
  /// trunk runs on the Neural Engine of an iPhone or iPad: Apple documents
  /// that the Neural Engine there needs models of under 1 GB of weights
  /// (ml-stable-diffusion's `--chunk-unet`), and CoreML runs what it does not
  /// take on the CPU. Cut, Lebowski's 1.7 GB trunk ran wholly on an iPad Air's
  /// (M1) Neural Engine at about 40 ms a frame. A Mac takes it whole, and a cut
  /// costs it a millisecond, so it is cut on iOS only (CoreMLPreparation,
  /// step 7).
  var visionWeightLimit: Int64? {
    #if os(iOS)
      switch self {
      case .ane, .aneBoth: CoreMLPreparation.neuralEngineWeightLimit
      default: nil
      }
    #else
      nil
    #endif
  }

  /// What a build writes: 5 is every graph split on `ane` and Expand as Tile
  /// on both, 6 the plain graph, 7 the policy rewritten for the Neural
  /// Engine, 8 its constant gathers as slices too, 9 the hidden state read
  /// from where it is made, 10 `htp`'s split compiled without advanced
  /// activation fusion and its policy norms prescaled. An artifact prepared
  /// under another rebuilds.
  ///
  /// The Hexagon NPU's whole graph counts on its own: 7 with finite attention
  /// masks, 8 with constant attention masks as an added fp16 bias, 9 with the
  /// vision norms prescaled too, 10 with every norm in fp16-safe form, 11 back
  /// to the prescaled native norms (12, with GELU in its tanh form, was slower
  /// and was dropped), 13 with the state queues fp16 at the graph's edge, 14
  /// with the images uint8 at the edge and their normalization folded (the
  /// uint8 images moved part of the graph to the CPU), 15 with the
  /// normalization folded alone, 16 with it and int8 weights the test app's
  /// experiments (tagged in the artifact's name), 17 with int8 alone (the fold
  /// put N16's lead 8.4 m from the CPU's, not 2.1), 18 compiled with QNN's
  /// advanced activation fusion off (android/qnn, upstream #38).
  public var prepareVersion: Int {
    if layout == .hexagonWhole { return 18 }
    if usesHTP { return 10 }
    if layout == .plain { return 6 }
    return policyOnNeuralEngine ? 9 : 5
  }

  var usesHTP: Bool { sessions.contains { $0.unit == .htp } }

  var usesCoreML: Bool {
    sessions.contains { if case .coreML = $0.unit { true } else { false } }
  }
}

/// What runs one session, and how the artifact's manifest names it.
enum OrtUnit: Equatable {
  /// CoreML on these compute units, its compiled model kept in the artifact.
  case coreML(String)
  /// QNN on the Hexagon NPU, compiled into onnxruntime's EP context at build.
  case htp
  /// QNN on the Adreno GPU.
  case qnnGPU
  case cpu

  /// A manifest entry's unit. QNN and CPU sessions name theirs; a CoreML one
  /// names its compute units, or null for the CPU in older artifacts.
  init?(entry: [String: Any]) {
    switch entry["unit"] as? String {
    case "htp": self = .htp
    case "gpu": self = .qnnGPU
    case "cpu": self = .cpu
    case nil where entry.keys.contains("units"): self = (entry["units"] as? String).map(OrtUnit.coreML) ?? .cpu
    default: return nil
    }
  }

  func entry(model file: String, session: String) -> [String: Any] {
    switch self {
    case .coreML(let units): ["model": file, "units": units, "cache": "coreml-\(session)"]
    case .htp: ["model": file, "unit": "htp"]
    case .qnnGPU: ["model": file, "unit": "gpu"]
    case .cpu: ["model": file, "unit": "cpu"]
    }
  }
}

/// onnxruntime in process, on one of its profiles: the Swift form of the
/// Python ort backend. The artifact is a directory of the sessions' models
/// and their manifest (OrtArtifact), CoreML's compiled models or QNN's EP
/// context beside them.
///
/// Nothing QNN has run on a Snapdragon yet: its options follow onnxruntime
/// 1.29's QNN documentation and source.
public final class OrtBackend: EngineBackend {
  /// A first NPU compile with no earlier build to go by. The QNN graph
  /// finalization of a big model is minutes on a phone (unmeasured).
  static let expectedCompileSeconds = 180.0

  public let name = "ort"
  /// A directory: the prepared model and the compiled caches.
  public let suffix = ".ortcache"
  public let profile: OrtProfile
  /// Keep the GPU clocked up between frames (Metal), or the NPU in burst
  /// mode rather than sustained (QNN).
  public let keepAlive: Bool
  /// Keep the CPU warm between the frames the Neural Engine or the NPU runs.
  public let keepCPUWarm: Bool
  /// Load validated single-subgraph Core ML sessions directly through Apple's Core ML framework.
  public let nativeCoreML: Bool
  private let preparer: any ModelPreparer
  private let chip: String
  private let log = ServerLog(category: "ort")

  /// Whether a load tries QNN's HTP shared memory (`loadEngine`): the test
  /// app's, until a phone that has it has run it.
  public let tryNpuSharedMemory: Bool
  /// What the preparation tries for the whole NPU (`CoreMLPreparation.Experiment`):
  /// the test app's switches. Artifacts are tagged with them.
  public let experiments: Set<CoreMLPreparation.Experiment>

  /// `chip` names what the artifacts are valid for: on Android the SoC's
  /// model, "SM8650" (Build.SOC_MODEL), which a QNN context is compiled for.
  /// Nil is the Apple chip on Apple platforms and "cpu" elsewhere.
  public init(
    profile: OrtProfile, preparer: any ModelPreparer, keepAlive: Bool = true, keepCPUWarm: Bool = true, nativeCoreML: Bool = true, chip: String? = nil,
    tryNpuSharedMemory: Bool = false, experiments: Set<CoreMLPreparation.Experiment> = [], offersExperiments: Bool = false
  ) {
    self.tryNpuSharedMemory = tryNpuSharedMemory
    self.experiments = profile == .htpWhole ? experiments : []
    self.offersExperiments = offersExperiments && profile == .htpWhole
    self.profile = profile
    self.preparer = preparer
    self.keepAlive = keepAlive
    self.keepCPUWarm = keepCPUWarm
    self.nativeCoreML = nativeCoreML
    self.chip = HostChip.resolve(chip)
  }

  public var runtimeVersion: String { OrtRuntime.version }

  /// Whether a benchmark sweeps the experiments (the test app's).
  private let offersExperiments: Bool

  public func tag() -> String {
    let base = "\(name)\(sanitize(runtimeVersion)).\(deviceTag())"
    return experiments.isEmpty ? base : "\(base).x-\(CoreMLPreparation.Experiment.name(experiments))"
  }

  public var experimentName: String? {
    offersExperiments ? CoreMLPreparation.Experiment.name(experiments) : nil
  }

  public func experimentBackends() -> [(name: String, backend: any EngineBackend)] {
    guard offersExperiments else { return [] }
    // The set this backend runs is built and timed too, first, as the
    // control: an experiment engine runs without the CPU kept warm and late
    // in a warm phone's benchmark, so it is compared with its own kind
    // (carrot.60: 54.7 ms for the loaded engine, 56.6-58.6 for experiments).
    let sets = [experiments] + CoreMLPreparation.Experiment.combinations.filter { $0 != experiments }
    return sets.enumerated().map { index, set in
      (
        CoreMLPreparation.Experiment.name(set) + (index == 0 ? " (control)" : ""),
        OrtBackend(
          profile: profile, preparer: preparer, keepAlive: keepAlive, keepCPUWarm: false, chip: chip, experiments: set) as any EngineBackend
      )
    }
  }

  /// A model the Hexagon NPU takes in chunks: BMRLNAP's four loaded, a
  /// variant or an experiment build beside them could not create its
  /// context (QNN error 1002, Galaxy Tab S9, carrot.58).
  public func fillsTheAccelerator(model: URL) -> Bool {
    profile == .htpWhole && Files.size(of: model) >= CoreMLPreparation.deviceChunkFrom(model: model)
  }

  /// onnxruntime on the CPU for the same chip: what a benchmark checks the
  /// NPU's or the GPU's results against.
  public func referenceBackend() -> (any EngineBackend)? {
    guard profile != .cpu, OrtProfile.available.contains(.cpu) else { return nil }
    return OrtBackend(profile: .cpu, preparer: preparer.with(experiments: []), keepAlive: false, keepCPUWarm: false, chip: chip)
  }

  /// Carrot's auxiliary camera models: on QNN's GPU where this profile has
  /// QNN (a Snapdragon), so the NPU stays the driving model's, else the CPU.
  public var aux: (any AuxBackend)? {
    OrtAuxBackend(qnn: [.htp, .htpWhole, .gpu].contains(profile))
  }

  /// Where the model is prepared for CoreML: the prepared copy, CoreML's
  /// working copy while it builds, and the Neural Engine's compiled copy.
  public func storageNeed(modelBytes: Int64) -> StorageNeed? {
    profile.usesCoreML ? .coreML(modelBytes: modelBytes) : nil
  }

  /// An artifact of any profile on this chip that this build can never load:
  /// made by another onnxruntime, or by an older preparation of its profile
  /// (OrtArtifact.open would only rebuild it). An artifact of another chip,
  /// or without the sidecar's fields, is not judged.
  public func isStale(artifactMeta meta: [String: Any]) -> Bool {
    guard meta["backend"] as? String == name, let device = meta["device"] as? String,
      let built = OrtProfile.allCases.first(where: { sanitize("\($0.rawValue)-\(chip)") == device })
    else { return false }
    if let runtime = meta["onnxruntime"] as? String, runtime != runtimeVersion { return true }
    guard let prepare = (meta["prepare"] as? NSNumber)?.intValue else { return false }
    return prepare != built.prepareVersion
  }

  public func deviceTag() -> String {
    sanitize("\(profile.rawValue)-\(chip)")
  }

  public func deriveSpec(model: URL, sha256: String, nbytes: Int64, frameSkip: Int) throws -> ModelSpec {
    try preparer.readSpec(model: model, sha256: sha256, nbytes: nbytes, frameSkip: frameSkip)
  }

  /// QNN's options for a unit, as onnxruntime 1.29 names them.
  func providerOptions(_ unit: OrtUnit) -> [String: String] {
    switch unit {
    case .htp:
      [
        // burst holds the clocks up between frames, the counterpart of the
        // Mac's GPU keep-alive; sustained trades speed for less heat.
        "htp_performance_mode": keepAlive ? "burst" : "sustained_high_performance",
        // the slowest finalization and the fastest graph: it runs once, at build
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_fp16_precision": "1",
        "qnn_context_priority": "high",
      ].merging(htpBackend) { $1 }
    case .qnnGPU: ["backend_type": "gpu", "qnn_context_priority": "high"]
    case .coreML, .cpu: [:]
    }
  }

  /// libQnnHtp.so through the shim that turns QNN's advanced activation fusion
  /// off (android/qnn/htp_no_activation_fusion.c, upstream #38): fused, the
  /// fp16 NPU failed verify_parity on six slices on an SM8650 and an 8 Gen 2.
  /// The shim ships only in the Android app; elsewhere, and for the
  /// `activation-fusion` experiment, QNN's own backend.
  private var htpBackend: [String: String] {
    #if os(Android)
      if !experiments.contains(.activationFusion) { return ["backend_path": "libJetlinkQnnHtpNoFusion.so"] }
    #endif
    return ["backend_type": "htp"]
  }

  /// A session of `unit` on `model`, with today's options: the performance
  /// mode is a setting, not part of the artifact.
  func plan(_ unit: OrtUnit, model: URL, cache: URL?, native: Bool? = nil) -> SessionPlan {
    switch unit {
    case .coreML(let units): SessionPlan(model: model, computeUnits: units, cacheDirectory: cache, native: native)
    case .htp: SessionPlan(model: model, provider: "QNN", options: providerOptions(unit), label: "QNN(htp)", usesNeuralEngine: true)
    case .qnnGPU: SessionPlan(model: model, provider: "QNN", options: providerOptions(unit), label: "QNN(gpu)", usesGPU: true)
    case .cpu: SessionPlan(model: model, provider: nil, threads: HostChip.cpuThreads, label: "CPU")
    }
  }

  private func plans(_ artifact: URL, _ manifest: [[String: Any]]) -> [SessionPlan] {
    manifest.map { entry in
      plan(
        OrtUnit(entry: entry)!, model: artifact.appending(path: entry["model"] as! String),
        cache: (entry["cache"] as? String).map { artifact.appending(path: $0, directoryHint: .isDirectory) },
        native: entry["native"] as? Bool)
    }
  }

  // MARK: build

  public func build(model: URL, artifact: URL, report: @escaping ProgressFn, metaExtra: [String: Any]) throws {
    let started = Date()
    let expect = Artifact.sidecar(artifact)
    try Artifact.build(artifact, metaExtra: metaExtra, report: report) { staged in
      try FileManager.default.createDirectory(at: staged, withIntermediateDirectories: true)
      report("patch", 0, profile.usesCoreML ? "preparing the model for CoreML" : "preparing the model")
      logMemory("before preparing \(model.lastPathComponent)")
      let prepared = try preparer.with(experiments: experiments).prepare(
        model: model, into: staged, layout: profile.layout, policyOnNeuralEngine: profile.policyOnNeuralEngine,
        prescaleLayerNorm: profile.prescaleLayerNorm, visionWeightLimit: profile.visionWeightLimit
      ) {
        CoreMLPreparation.cacheKey(stem: artifact.deletingPathExtension().lastPathComponent, part: $0)
      }
      log.info("prepared \(model.lastPathComponent): \(prepared.summary)")
      logMemory("prepared")
      let sessions: [(name: String, unit: OrtUnit)]
      // A large model on the Hexagon NPU comes in chunks, each a session of
      // its own on the NPU, compiled one at a time and run in order.
      if profile.layout == .hexagonWhole, prepared.parts.count > 1, prepared.parts.allSatisfy({ CoreMLPreparation.isChunk($0.name) }) {
        sessions = prepared.parts.map { (name: $0.name, unit: OrtUnit.htp) }
        log.info("\(model.lastPathComponent) goes to the NPU in \(sessions.count) chunks, compiled one at a time")
      } else {
        sessions = try OrtBackend.sessions(for: prepared.parts.map(\.name), profile.sessions)
      }
      report("patch", 1, "prepared")

      let took = (expect["compile_seconds"] as? NSNumber)?.doubleValue ?? OrtBackend.expectedCompileSeconds
      let compileStarted = Date()
      var manifest: [[String: Any]] = []
      for (session, part) in zip(sessions, prepared.parts) {
        let entry = session.unit.entry(model: part.file, session: session.name)
        switch session.unit {
        case .coreML:
          let cache = staged.appending(path: entry["cache"] as! String, directoryHint: .isDirectory)
          try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
          manifest.append(entry)
        case .htp:
          manifest.append(entry.merging(["model": try compileContext(session.name, file: part.file, in: staged, took: took, report: report)]) { $1 })
        case .qnnGPU, .cpu:
          manifest.append(entry)
        }
      }
      let compileSeconds = Date().timeIntervalSince(compileStarted)
      if sessions.contains(where: { $0.unit == .htp }) {
        report("compile", 1, "compiled in \(Int(compileSeconds.rounded())) s")
      }
      try OrtArtifact.writeManifest(manifest, in: staged)

      if profile.usesCoreML {
        return try checkCoreML(
          staged, manifest, weightBytes: prepared.parts.reduce(0) { $0 + $1.weightBytes }, expect: expect, model: model, started: started, report: report)
      }
      // Prove it runs before calling it built: minutes on a CPU, so it ticks.
      logMemory("loading the compiled model to check it runs")
      let providers = try Ticker.during(interval: 1, Ticker.paced("load", "loading the model to check it runs", took: 0, report: report)) {
        let engine = try OrtEngine(plans: plans(staged, manifest), device: deviceTag(), keepAlive: false, keepCPUWarm: false)
        defer { engine.close() }
        try engine.run()
        logMemory("the compiled model ran")
        return engine.providers
      }
      var meta = OrtArtifact.meta(self, manifest: manifest, providers: providers, model: model, started: started)
      meta["compile_seconds"] = pythonRound(compileSeconds, 1)
      meta["artifact_bytes"] = Files.size(of: staged)
      return meta
    }
  }

  /// Compiles an NPU session into its EP context, which then replaces its
  /// prepared model: the context carries the compiled graph and any nodes
  /// left to the CPU with their weights. Returns the file the session loads.
  private func compileContext(_ session: String, file: String, in staged: URL, took: Double, report: @escaping ProgressFn) throws -> String {
    let source = staged.appending(path: file)
    let context = staged.appending(path: "\(session)_ctx.onnx")
    report("compile", 0, "compiling \(session) for the NPU")
    logMemory("compiling \(session) for the NPU")
    let paced = Ticker.paced("compile", "compiling \(session) for the NPU", took: took, report: report)
    let log = log
    let tick: @Sendable (TimeInterval) -> Void = { elapsed in
      paced(elapsed)
      // the ticks are 2 s apart: one line each time another 10 s have gone by
      if Int(elapsed) / 10 != Int(elapsed - 2) / 10, let memory = MemoryStatus.describe() {
        log.info("compiling \(session), \(Int(elapsed)) s: memory \(memory)")
      }
    }
    try Ticker.during(interval: 2, tick) {
      let config = [
        "ep.context_enable": "1",
        "ep.context_file_path": context.path,
        // the context binary in a file of its own beside the model, not base64 inside it
        "ep.context_embed_mode": "0",
      ]
      _ = try OrtSession(model: source, provider: "QNN", options: providerOptions(.htp), config: config)
    }
    guard FileManager.default.fileExists(atPath: context.path) else {
      log.warning("onnxruntime wrote no EP context for \(session); each load will compile it again")
      return file
    }
    logMemory("compiled \(session)")
    try? FileManager.default.removeItem(at: source)
    // the weights the preparation kept beside a large model
    try? FileManager.default.removeItem(at: staged.appending(path: CoreMLPreparation.externalDataName(session)))
    return context.lastPathComponent
  }

  /// One line of the build's log with the app's and the phone's memory, where
  /// /proc has them.
  private func logMemory(_ when: String) {
    if let memory = MemoryStatus.describe() {
      log.info("\(when): memory \(memory)")
    }
  }

  /// A CoreML build's first session creation is the conversion and CoreML's
  /// compile, so its progress is read off the cache directories as they fill.
  private func checkCoreML(
    _ staged: URL, _ manifest: [[String: Any]], weightBytes: Int64, expect: [String: Any], model: URL, started: Date, report: @escaping ProgressFn
  ) throws -> [String: Any] {
    let caches = manifest.compactMap { ($0["cache"] as? String).map { staged.appending(path: $0, directoryHint: .isDirectory) } }
    let progress = CoreMLProgress(caches: caches, weightBytes: weightBytes, expect: expect)
    report("convert", 0, "converting for CoreML")
    let engineStarted = Date()
    let tick: @Sendable (TimeInterval) -> Void = { elapsed in
      let (stage, frac, msg) = progress.tick(elapsed: elapsed)
      report(stage, frac, msg)
    }
    let sessions = plans(staged, manifest)
    // The engine is gone before the native probe below loads a model again.
    let (providers, converted, compiled, compileSeconds) = try {
      let engine = try Ticker.during(interval: 2, tick) {
        try OrtEngine(plans: sessions, device: deviceTag(), keepAlive: false, keepCPUWarm: false, nativeCoreML: false)
      }
      defer { engine.close() }
      let (converted, compiled) = progress.measure()
      let compileSeconds = Date().timeIntervalSince(engineStarted)
      report("convert", 1, "converted \(formatBytes(converted))")
      report("compile", 1, "compiled in \(Int(compileSeconds.rounded())) s")
      // Prove it runs before calling it built.
      try engine.run()
      return (engine.providers, converted, compiled, compileSeconds)
    }()
    // A load reads only the compiled model, so the MLProgram onnxruntime
    // converted each session to is dead weight beside it: on an M1 Pro with
    // 1.29.0 the artifact went from 2.2 GB to 1.4 GB, loading in 0.5 s with
    // outputs bit for bit the same. A phone has no room for both.
    let freed = CoreMLProgress.dropConvertedModels(caches)
    if freed > 0 {
      log.info("removed \(formatBytes(freed)) of converted model the compiled one replaces")
    }
    // Whether each CoreML session loads natively, decided once here and kept
    // in sessions.json: a load skips the probe for one recorded false. A cache
    // from before this (no "native") is probed at every load.
    var updatedManifest = manifest
    for (index, plan) in sessions.enumerated() where plan.provider == "CoreML" {
      updatedManifest[index]["native"] = CoreMLSession.loadsNatively(plan)
    }
    try OrtArtifact.writeManifest(updatedManifest, in: staged)
    var meta = OrtArtifact.meta(self, manifest: updatedManifest, providers: providers, model: model, started: started)
    if let limit = profile.visionWeightLimit {
      meta["vision_weight_limit"] = limit
    }
    let placement = placements(staged, manifest)
    if !placement.isEmpty {
      meta["placement"] = placement
    }
    meta["convert_bytes"] = converted
    meta["compile_bytes"] = compiled
    meta["compile_seconds"] = pythonRound(compileSeconds, 1)
    meta["freed_bytes"] = freed
    return meta
  }

  /// QNN's HTP shared memory needs FastRPC's remote_register_buf_attr2,
  /// which some phones' vendor libcdsprpc lacks (a Galaxy Tab S9 on Android
  /// 16): onnxruntime then cannot make the session at all. So the option is
  /// never compiled in, only asked for at load.
  static let sharedMemoryOption = "enable_htp_shared_memory_allocator"

  /// The engine with its buffers in the NPU's shared memory where the phone
  /// can, else as before.
  private func loadEngine(_ plans: [SessionPlan]) throws -> OrtEngine {
    if profile == .htpWhole && tryNpuSharedMemory {
      do {
        let shared = plans.map { $0.with(option: OrtBackend.sharedMemoryOption, "1") }
        return try OrtEngine(plans: shared, device: deviceTag(), keepAlive: keepAlive, keepCPUWarm: keepCPUWarm, nativeCoreML: nativeCoreML, sharedMemory: true)
      } catch {
        log.warning("NPU shared memory unavailable, buffers on the heap: \(error)")
      }
    }
    return try OrtEngine(plans: plans, device: deviceTag(), keepAlive: keepAlive, keepCPUWarm: keepCPUWarm, nativeCoreML: nativeCoreML)
  }

  // MARK: variants

  /// The loaded model's artifact under each way of running it this build
  /// can choose without compiling again: NPU shared memory on or off, and
  /// FastRPC's 100 us wake-up on or off. Each runs 8 frames to settle and
  /// 60 timed, one at a time, beside the loaded engine. Lines for the log.
  public func compareVariants(artifact: URL, progress: @escaping (String) -> Void) -> [String] {
    guard profile == .htpWhole else { return [] }
    guard let (manifest, _) = try? OrtArtifact.open(artifact, version: profile.prepareVersion, check: { _ in nil }) else {
      return ["variants: the artifact did not open"]
    }
    var variants: [(name: String, shared: Bool, rpc: Bool)] = [("plain", false, false), ("rpc 100us", false, true)]
    if tryNpuSharedMemory {
      variants += [("shared memory", true, false), ("shared memory + rpc 100us", true, true)]
    }
    var results: [String] = []
    for (i, v) in variants.enumerated() {
      progress("variants: \(i + 1)/\(variants.count) \(v.name)")
      do {
        let plans = self.plans(artifact, manifest).map { plan -> SessionPlan in
          var options = plan.options
          if v.rpc { options["rpc_control_latency"] = "100" }
          if v.shared { options[OrtBackend.sharedMemoryOption] = "1" }
          return SessionPlan(
            model: plan.model, provider: plan.provider, options: options, threads: plan.threads, label: plan.label, usesGPU: plan.usesGPU,
            usesNeuralEngine: plan.usesNeuralEngine)
        }
        let engine = try OrtEngine(plans: plans, device: deviceTag(), keepAlive: keepAlive, keepCPUWarm: false, sharedMemory: v.shared)
        defer { engine.close() }
        var ms: [Double] = []
        for run in 0..<68 {
          let t = ProcessInfo.processInfo.systemUptime
          try engine.run()
          if run >= 8 { ms.append((ProcessInfo.processInfo.systemUptime - t) * 1000) }
        }
        ms.sort()
        let label = v.shared && !engine.usesSharedMemory ? "\(v.name) (shared memory unavailable)" : v.name
        results.append(String(format: "%@ p50 %.2f p90 %.2f ms", label, ms[ms.count / 2], ms[ms.count * 9 / 10]))
      } catch {
        let reason = "\(error)".contains("remote_register_buf_attr2") ? "this phone's FastRPC cannot" : "\(error)".prefix(160).description
        results.append("\(v.name) unavailable (\(reason))")
      }
    }
    return ["variants (the loaded model, 60 runs each): " + results.joined(separator: "; ")]
  }

  /// Where CoreML plans to run each session, logged and kept in the sidecar:
  /// the only place a session the Neural Engine's compiler has stopped taking
  /// shows, short of a benchmark.
  private func placements(_ staged: URL, _ manifest: [[String: Any]]) -> [[String: Any]] {
    var entries: [[String: Any]] = []
    for entry in manifest {
      guard case .coreML(let units) = OrtUnit(entry: entry), let cache = entry["cache"] as? String,
        let placement = CoreMLPlacement.read(cache: staged.appending(path: cache, directoryHint: .isDirectory), units: units)
      else { continue }
      let session = (entry["model"] as? String).map { ($0 as NSString).deletingPathExtension } ?? cache
      log.info("placement, \(placement.summary(session: session, wantsNeuralEngine: units.contains("NeuralEngine") || units == "ALL"))")
      entries.append(placement.entry(session: session))
    }
    return entries
  }

  /// Each prepared part's session, in order: the profile's own, or for a
  /// trunk in pieces (vision, vision2, ...) the vision session's unit for
  /// every piece.
  static func sessions(for parts: [String], _ named: [(name: String, unit: OrtUnit)]) throws -> [(name: String, unit: OrtUnit)] {
    let sessions = parts.compactMap { part in
      named.first { $0.name == part || ($0.name == "vision" && part.hasPrefix("vision")) }.map { (name: part, unit: $0.unit) }
    }
    let kinds = parts.map { $0.hasPrefix("vision") ? "vision" : $0 }.reduce(into: [String]()) { if $0.last != $1 { $0.append($1) } }
    guard sessions.count == parts.count, kinds == named.map(\.name) else {
      throw HostError.failed("the preparation wrote \(parts), expected \(named.map(\.name))")
    }
    return sessions
  }

  /// Whether an artifact prepared before the trunk was cut holds it as one
  /// vision model of more than `limit` bytes. Its file is the weights and
  /// the graph, so a piece within the limit is never mistaken for one: the
  /// graph is a few MB, and the margin 64.
  static func oneOversizedTrunk(_ artifact: URL, _ manifest: [[String: Any]], limit: Int64) -> Bool {
    let vision = manifest.compactMap { $0["model"] as? String }.filter { $0.hasPrefix("vision") }
    guard vision.count == 1 else { return false }
    return Files.size(of: artifact.appending(path: vision[0])) > limit + 64_000_000
  }

  // MARK: load

  public func load(artifact: URL, report: @escaping ProgressFn) throws -> any Engine {
    let (manifest, meta) = try OrtArtifact.open(artifact, version: profile.prepareVersion) { entry in
      guard let unit = OrtUnit(entry: entry) else { return "a session names no unit" }
      // Without its compile, onnxruntime would recompile under a "loading"
      // that never moves. Rebuild instead, which reports progress. Only the
      // compile is looked for: the converted MLProgram beside it is dropped
      // after the build (dropConvertedModels).
      guard case .coreML = unit, let cache = entry["cache"] as? String else { return nil }
      let contents = (try? FileManager.default.contentsOfDirectory(atPath: artifact.appending(path: cache, directoryHint: .isDirectory).path)) ?? []
      return contents.isEmpty ? "the CoreML cache for \(entry["model"] as? String ?? cache) is empty" : nil
    }
    if !experiments.contains(.mergedWhole), let problem = OrtArtifact.staleMerge(layout: profile.layout, sessions: manifest.count, meta: meta) {
      throw ArtifactInvalid("\(artifact.lastPathComponent): \(problem)")
    }
    if let limit = profile.visionWeightLimit, (meta["vision_weight_limit"] as? NSNumber)?.int64Value != limit,
      OrtBackend.oneOversizedTrunk(artifact, manifest, limit: limit)
    {
      throw ArtifactInvalid(
        "\(artifact.lastPathComponent): its vision trunk is one piece of over \(limit / 1_000_000) MB, which the Neural Engine does not take here")
    }
    let what = profile.usesCoreML ? "the CoreML model" : "the model"
    let (engine, seconds) = try Artifact.load(artifact, meta: meta, what: what, report: report) {
      try loadEngine(plans(artifact, manifest))
    }
    log.info("onnxruntime sessions on \(profile.rawValue) in \(String(format: "%.1f", seconds)) s: \(engine.providers.joined(separator: " then "))")
    return engine
  }
}

/// What a CoreML session creation is doing, read off its cache directory:
/// onnxruntime writes the converted MLProgram first, then CoreML compiles it
/// into `compiled_model.mlmodelc`. Which one is growing is the stage.
final class CoreMLProgress: @unchecked Sendable {
  static let compiledDir = "compiled_model.mlmodelc"
  /// The last resort for the compile's fraction, only on a first build.
  static let expectedCompileSeconds = 10.0

  let caches: [URL]
  let weightBytes: Int64
  let expect: [String: Any]

  init(caches: [URL], weightBytes: Int64, expect: [String: Any]) {
    self.caches = caches
    self.weightBytes = weightBytes
    self.expect = expect
  }

  func measure() -> (converted: Int64, compiled: Int64) {
    var converted: Int64 = 0
    var compiled: Int64 = 0
    for cache in caches {
      guard let walker = FileManager.default.enumerator(at: cache, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { continue }
      for case let file as URL in walker {
        guard let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true else { continue }
        let size = Int64(values.fileSize ?? 0)
        if file.pathComponents.contains(CoreMLProgress.compiledDir) {
          compiled += size
        } else {
          converted += size
        }
      }
    }
    return (converted, compiled)
  }

  func tick(elapsed: TimeInterval) -> (String, Double, String) {
    let (converted, compiled) = measure()
    if compiled == 0 {
      let total = weightBytes > 0 ? weightBytes : ((expect["convert_bytes"] as? NSNumber)?.int64Value ?? 0)
      let frac = total > 0 ? min(0.95, Double(converted) / Double(total)) : 0
      let of = total > 0 ? " of \(formatBytes(total))" : ""
      return ("convert", frac, "converting for CoreML, \(formatBytes(converted))\(of) written")
    }
    if let total = (expect["compile_bytes"] as? NSNumber)?.int64Value, total > 0 {
      return ("compile", min(0.95, Double(compiled) / Double(total)), "compiling for CoreML, \(formatBytes(compiled)) of \(formatBytes(total)) written")
    }
    let took = (expect["compile_seconds"] as? NSNumber)?.doubleValue ?? CoreMLProgress.expectedCompileSeconds
    return ("compile", min(0.95, elapsed / took), "compiling for CoreML, \(formatBytes(compiled)) written, \(Int(elapsed)) s elapsed")
  }

  /// Deletes each session's MLProgram `Data` directory once CoreML's
  /// compile of it exists beside it. Returns the bytes freed.
  static func dropConvertedModels(_ caches: [URL]) -> Int64 {
    let fm = FileManager.default
    var freed: Int64 = 0
    for cache in caches {
      guard let walker = fm.enumerator(at: cache, includingPropertiesForKeys: [.isDirectoryKey]) else { continue }
      var converted: [URL] = []
      for case let url as URL in walker where url.lastPathComponent == "Data" {
        guard (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }
        if fm.fileExists(atPath: url.deletingLastPathComponent().appending(path: compiledDir, directoryHint: .isDirectory).path) {
          converted.append(url)
        }
        walker.skipDescendants()
      }
      for url in converted {
        freed += Files.size(of: url)
        try? fm.removeItem(at: url)
      }
    }
    return freed
  }
}
