import Foundation

/// A driving model prepared for onnxruntime's CoreML provider, as the
/// `simplify` branch's ORT backend prepares it (`_prepared_model(for_coreml=
/// True)`, `_stage` and `_with_cache_key` in jetlink/server/backends/ort):
///
/// 1. strip tinygrad's `org.tinygrad` layout ops;
/// 2. retype uint8 image inputs to fp16 and drop the head Cast, if any input is uint8;
/// 3. write negative constant Gather indices from the front;
/// 4. rewrite MatMul+Add as Gemm with a transposed weight (transB=1);
/// 5. rewrite repeat-only Expands as Tiles;
/// 6. for `.aneWhole` only (`layout='ane-whole'`), feed the policy's fp16
///    LayerNormalizations their input times 1/8, run the heads after the
///    vision trunk in fp32, and give attention masks a finite fill for -inf
///    (`Patches.finiteSoftmaxMasks`, which Python's preparation does not do);
/// 6a. when the policy runs on the Neural Engine (`policyOnNeuralEngine`),
///    rewrite each constant attention mask's Where as an Add and fold the
///    middle axes of each four-axis MatMul by a constant: the Neural
///    Engine's compiler on macOS 27 takes neither as exported, and the
///    attention around them falls to the CPU. Then read a Slice that takes
///    one input of a Concat back out of it from that input, which is how
///    the next hidden state leaves the 18452 wide `outputs` the Neural
///    Engine cannot hold, and write constant Gathers as Slices, a few
///    runs of indices as a Slice each and a Concat. Swift's alone, not
///    Python's;
/// 7. cut the graph where the vision trunk ends (`.split`, writing
///    vision.onnx and policy.onnx), or keep it whole (`.whole` and
///    `.aneWhole`, model.onnx). With `visionWeightLimit`, a trunk of more
///    weight bytes than that is cut again into pieces within it (vision.onnx,
///    vision2.onnx, ...): on iPhone and iPad the Neural Engine does not take
///    a model of 1 GB of weights or more, and one it does not take runs on
///    the CPU. A policy cut off for the Neural Engine then has its fp32
///    inputs and outputs retyped to fp16, the queues it shifts among them,
///    so that all of it runs there. Swift's alone, not Python's;
/// 8. give each file a COREML_CACHE_KEY in its metadata_props.
///
/// `.plain` is TensorRT's preparation (`onnx_patch.patch_file`, what
/// trt/build.py parsed), and onnxruntime's CPU provider's: steps 1 and 2
/// only, the whole graph, no cache key. The other steps work around CoreML's
/// provider, which neither needs; the CPU provider on Android runs step 4's
/// transposed fp16 Gemm on one thread, a hundred times slower than MatMul.
///
/// The files are what Python's onnx.save writes for the same model: field
/// for field, and byte for byte on a model Python wrote.
///
/// Memory is the point, because an iPhone runs this. The source is
/// memory-mapped and only the graph's structure is decoded; each weight stays
/// a range of the mapped file until it is copied to the output. The
/// transposed Gemm weights, about 671 MB on the big models, and the fp32
/// head weights are made a few MB at a time while they are written. Every message's length is known
/// before it is written, so the output streams to disk in one pass.
public enum CoreMLPreparation {
  public enum Layout: Sendable {
    /// The vision trunk and the rest as two models: vision.onnx and policy.onnx.
    case split
    /// One model: model.onnx.
    case whole
    /// One model prepared for the whole graph on the Neural Engine
    /// (`--device ane-whole`): model.onnx, with the policy's norms prescaled
    /// and the vision heads in fp32.
    case aneWhole
    /// `aneWhole` for a Snapdragon's Hexagon NPU (`htp-whole`): the vision's
    /// norms prescaled too (`prescaleVisionLayerNorm`) and GELU in its tanh
    /// form (`tanhGelu`).
    case hexagonWhole
    /// One model for TensorRT or the CPU: model.onnx, tinygrad's ops
    /// stripped and the images fp16, nothing else changed.
    case plain
    /// `.plain`, cut where the vision trunk ends: vision.onnx and
    /// policy.onnx, for a TensorRT engine that starts the trunk as soon as
    /// a frame is staged and the policy when its request comes.
    case plainSplit
  }

  /// What type the image inputs keep in a `.plain` preparation.
  public enum Images: String, Sendable {
    /// Every uint8 input retyped to fp16, the head Cast dropped (TensorRT 10.3
    /// takes no uint8 input).
    case fp16
    /// As the model came: uint8 inputs, uint8 queues, the head Cast.
    case uint8
    /// `.fp16`, then the stateful frame input back to uint8 with a Cast
    /// behind it: the host copies bytes, the device casts.
    case cast
  }

  /// Which tensors a probe preparation makes graph outputs: up to `limit`
  /// of those the listed ops write, spread over the graph, or exactly
  /// `names` where the graph has them.
  public struct ProbeRequest: Sendable {
    public var ops: Set<String>
    public var limit: Int
    public var names: [String]?

    public init(ops: Set<String> = ["LayerNormalization", "Softmax", "Gelu", "MatMul", "Gemm", "Conv"], limit: Int = 160, names: [String]? = nil) {
      self.ops = ops
      self.limit = limit
      self.names = names
    }
  }

  /// What a test build may try on the Hexagon NPU beyond what it ships,
  /// each measured against the rest (the test app's experiment sweep).
  public enum Experiment: String, CaseIterable, Sendable, Comparable {
    /// Big weights as int8 with a DequantizeLinear (`int8Weights`). Not in
    /// the sweep: N16 583 ms a run on a Galaxy Tab S9 (carrot.41).
    case int8
    /// The vision norms without their 1/32 (`prescaleVisionLayerNorm`), the
    /// fix an 8 Elite (v79) needed; an 8 Gen 2 (v73) ran N16 right without
    /// it, and its Muls were about 9% of the NPU's cycles (carrot.47).
    case noVisionPrescale = "no-vision-prescale"
    /// The 1/32 in the convolution's weight and bias where a vision norm
    /// takes a convolution's output, rather than a Mul before the norm.
    case foldVisionPrescale = "fold-vision-prescale"
    /// The policy's norms (prescaled by 1/8) given a row guard that brings a
    /// row's peak under fp16's reach (`guardPolicyLayerNorm`): on a real road
    /// N16's temporal residual norms overflow fp16 at 1/8, on the benchmark's
    /// random bytes they do not. On a Y700 (carrot.49) 4x further from the
    /// CPU on random bytes than without: out of the sweep.
    case policyNormGuard = "policy-norm-guard"
    /// Every norm in carrot.23's fp16-safe form (`safeLayerNorm`), after the
    /// prescales. On a Y700 (carrot.49) 0.71 m from the CPU, 36 ms: out.
    case safeNorms = "safe-norms"
    /// The guard with a peak of 224: only rows past fp16's square are
    /// scaled, so on random bytes only the ops differ from what ships.
    case normGuard224 = "norm-guard-224"
    /// The guard folded into the 1/8 prescale's one Mul, peak 224
    /// (`guardPolicyPrescale`): the norm still reads a Mul's output.
    case normGuard224One = "norm-guard-224-one"
    /// The same at a peak of 128.
    case normGuard128One = "norm-guard-128-one"
    /// norm-guard-224 on the residual norms alone (an Add's output, 256+
    /// wide): on a Fold 7 over road frames norm-guard-224 took N16 from 0.75 m
    /// to 0.45 m, but 0.39 to 0.55 m on random bytes, with ops on 76 norms.
    case normGuardRes224 = "norm-guard-res-224"
    /// The guard on N16's 18 norms a road takes past 128 over 1/8, peak 224.
    case normGuardHot224 = "norm-guard-hot-224"
    /// The same, peak 192.
    case normGuardHot192 = "norm-guard-hot-192"
    /// The same, peak 240: closest under fp16's square (65504).
    case normGuardHot240 = "norm-guard-hot-240"
    /// A model in chunks (`chunkFrom` and up) in three rather than one per
    /// `chunkWeights`: one NPU call fewer, ~590 MB a compile. carrot.59's
    /// chunks-2 (~880 MB) took a Galaxy Tab S9 to 0.4 GB free and Android
    /// ended the app. BMRLNAP in four ran 57.9 ms a frame there (carrot.58).
    case chunks3 = "chunks-3"
    /// A ConvNeXt MLP's Gelu between its two Gemms on their [N, C] with no
    /// reshape either side (`flatElementwiseBetweenGemms`): the same values,
    /// two Reshapes a block fewer; the Gemm rewrite's reshape_out was 12% of
    /// N16's NPU cycles on a Galaxy Tab S9 (carrot.24). Out of the sweep: on
    /// the Tab S9 BMRLNAP ran 121 ms with it against 58 without (carrot.60);
    /// QNN fuses each Gemm with its reshape, and lost that.
    case flatGelu = "flat-gelu"
    /// ConvNeXt's layer scale in fc2's weight and bias (`foldLayerScale`):
    /// the Muls were 11.7% of BMRLNAP's NPU cycles on a Galaxy Tab S9
    /// (carrot.59); each scaled weight rounds once more in fp16.
    case foldLayerScale = "fold-layer-scale"
    /// A forecast merged onto the driving model in one graph with it, as up
    /// to carrot.83 (`Split.merged`): what the split is measured against.
    case mergedWhole = "merged-one-piece"
    /// QNN's advanced activation fusion left on, as up to carrot.92: the
    /// shim (android/qnn) bypassed, what the fusion-off NPU is measured
    /// against. Upstream #38: fused, the fp16 NPU failed verify_parity on six
    /// output slices on an SM8650 and passed with it off, an 8 Gen 2 too.
    case activationFusion = "activation-fusion"

    public static func < (a: Experiment, b: Experiment) -> Bool { a.rawValue < b.rawValue }

    /// "fold+int8", or "none".
    public static func name(_ set: Set<Experiment>) -> String {
      set.isEmpty ? "none" : set.sorted().map(\.rawValue).joined(separator: "+")
    }

    /// What the sweep tries: the precision candidates for an 8 Elite's N16
    /// (carrot.50-test). The vision-prescale ones (carrot.48) were for an
    /// 8 Gen 2's speed and stay switchable but out of the sweep.
    /// carrot.60-test: the speed candidates for a 1.7 GB model on an 8 Gen 2
    /// (BMRLNAP 57.9 ms in four chunks; by carrot.59's profile layer_norm
    /// 20.5%, gelu 19.9%, the Gemms 19.3%, mul 11.7%, the prescales 7.6%),
    /// and the vision prescale left out or folded, which an 8 Gen 2's N16
    /// did not need for speed but did for precision (carrot.48).
    /// carrot.61-test: flat-gelu is out (121 ms against 58, carrot.60), and
    /// fold-vision-prescale (no faster than leaving it out).
    public static let swept: [Experiment] = [.foldLayerScale, .chunks3, .noVisionPrescale]

    /// None, the merged model in one piece, then each swept experiment alone,
    /// then all three together.
    public static var combinations: [Set<Experiment>] {
      [[], [.mergedWhole], [.activationFusion]] + swept.map { [$0] } + [[.foldLayerScale, .chunks3, .noVisionPrescale]]
    }
  }

  public struct Part: Sendable, Equatable {
    /// "vision" (then "vision2", ... for a trunk in pieces), "policy" or
    /// "model"; the file is `<name>.onnx`.
    public let name: String
    public let url: URL
    /// The initializers' raw_data bytes in this part, which is what
    /// onnxruntime writes out as the CoreML weight file. Python sums
    /// `len(t.raw_data)` the same way, so a tensor kept in the typed fields
    /// counts as 0.
    public let weightBytes: Int64
    /// `<name>.onnx.data` when the weights went there (`externalWeightsFrom`).
    public var dataURL: URL? = nil
  }

  public struct Report: Sendable, Equatable {
    public static func == (a: Report, b: Report) -> Bool {
      a.stripped == b.stripped && a.retypedImages == b.retypedImages && a.gathers == b.gathers && a.gemms == b.gemms
        && a.tiles == b.tiles && a.norms == b.norms && a.heads == b.heads && a.masks == b.masks && a.finiteMasks == b.finiteMasks && a.folds == b.folds && a.slices == b.slices
        && a.sources == b.sources && a.halved == b.halved && a.parts == b.parts
        && a.biasMasks == b.biasMasks && a.visionNorms == b.visionNorms && a.safeNorms == b.safeNorms && a.guardedNorms == b.guardedNorms && a.gelus == b.gelus && a.stateIO == b.stateIO && a.int8Weights == b.int8Weights && a.probes.map(\.name) == b.probes.map(\.name)
    }
    /// tinygrad layout ops bypassed.
    public let stripped: Int
    /// Whether uint8 image inputs were retyped to fp16.
    public let retypedImages: Bool
    /// Gathers whose negative index was rewritten.
    public let gathers: Int
    /// MatMul+Add pairs rewritten as Gemm.
    public let gemms: Int
    /// Expands rewritten as Tile.
    public let tiles: Int
    /// Policy LayerNormalizations prescaled; 0 unless the layout is `.aneWhole`.
    public let norms: Int
    /// Vision head nodes moved to fp32; 0 unless the layout is `.aneWhole`.
    public let heads: Int
    /// Softmax masks given a finite fill for -inf (`finiteSoftmaxMasks`); 0
    /// unless the layout is `.aneWhole`.
    public var finiteMasks: Int = 0
    /// Constant Softmax masks made an fp16 bias the scores add
    /// (`additiveSoftmaxMasks`); 0 unless the layout is `.aneWhole`.
    public var biasMasks: Int = 0
    /// Vision LayerNormalizations prescaled (`prescaleVisionLayerNorm`); 0
    /// unless the layout is `.aneWhole`.
    public var visionNorms: Int = 0
    /// LayerNormalizations in their fp16-safe form (`safeLayerNorm`); 0
    /// unless the layout is `.hexagonWhole`.
    public var safeNorms: Int = 0
    /// Policy LayerNormalizations given a row guard (`guardPolicyLayerNorm`);
    /// 0 unless the experiment asks for it.
    public var guardedNorms: Int = 0
    /// Exact GELUs made their tanh form (`tanhGelu`); 0 unless the layout is
    /// `.hexagonWhole`.
    public var gelus: Int = 0
    /// State queue pairs made fp16 at the graph's edge (`fp16StateIO`); 0
    /// unless the layout is `.hexagonWhole`.
    public var stateIO: Int = 0
    /// Weights made int8 (`int8Weights`); 0 unless asked for.
    public var int8Weights: Int = 0
    /// Gelus left between two Gemms on their [N, C] (`flat-gelu`).
    public var flatGelus: Int = 0
    /// Layer scales taken into fc2 (`fold-layer-scale`).
    public var layerScales: Int = 0
    /// The tensors made graph outputs for a probe, in graph order, with the
    /// op that writes each (`Patches.addProbes`); empty unless asked for.
    public var probes: [(name: String, op: String)] = []
    /// Attention-mask Wheres rewritten as Add; 0 unless the policy runs on the Neural Engine.
    public let masks: Int
    /// Four-axis MatMuls folded to three axes; 0 unless the policy runs on the Neural Engine.
    public let folds: Int
    /// Constant-index Gathers and GatherNDs rewritten as Slices; 0 unless the
    /// policy runs on the Neural Engine.
    public let slices: Int
    /// Slices of a Concat that take one of its inputs, read from that input
    /// instead; 0 unless the policy runs on the Neural Engine.
    public let sources: Int
    /// The policy part's fp32 inputs and outputs retyped to fp16; 0 unless
    /// the policy runs on the Neural Engine in a part of its own.
    public let halved: Int
    public let parts: [Part]
  }

  /// The metadata_props key onnxruntime's CoreML provider keys its
  /// compiled-model cache by.
  public static let cacheKeyProp = "COREML_CACHE_KEY"

  /// The Python server's `_cache_key(out_path, part)` with `stem` for the
  /// path's stem: ASCII letters and digits only, at most 63 characters. The
  /// stem is the artifact directory's, which carries the device tag, so the
  /// `ane`, `coreml` and `ane-whole` layouts key compile caches of their own.
  public static func cacheKey(stem: String, part: String) -> String {
    let kept = (stem + part).unicodeScalars.filter {
      ("A"..."Z").contains($0) || ("a"..."z").contains($0) || ("0"..."9").contains($0)
    }
    return String(String.UnicodeScalarView(kept.prefix(63)))
  }

  /// The most weight bytes a vision piece holds when the trunk runs on the
  /// Neural Engine: under 1 GB whether Apple counts 10^9 bytes or 2^30.
  /// Every 766 MB model's trunk is within it, so only Lebowski's 1.7 GB is
  /// cut.
  public static let neuralEngineWeightLimit: Int64 = 950_000_000

  public static func prepare(
    source: URL, into directory: URL, layout: Layout,
    images: Images = .fp16,
    policyOnNeuralEngine: Bool = false,
    prescaleLayerNorm: Bool = false,
    visionWeightLimit: Int64? = nil,
    cacheKey: (String) -> String,
    progress: ((Double) -> Void)? = nil,
    probes: ProbeRequest? = nil,
    experiments: Set<Experiment> = [],
    externalWeightsFrom: Int64 = CoreMLPreparation.externalWeightsFrom,
    chunkFrom: Int64 = CoreMLPreparation.chunkFrom
  ) throws -> Report {
    let data = try Data(contentsOf: source, options: .alwaysMapped)
    return try data.withUnsafeBytes { buf in
      try prepare(
        Source(bytes: buf), into: directory, layout: layout, images: images, policyOnNeuralEngine: policyOnNeuralEngine,
        prescaleLayerNorm: prescaleLayerNorm, visionWeightLimit: visionWeightLimit, cacheKey: cacheKey, progress: progress, probes: probes,
        experiments: experiments, externalWeightsFrom: externalWeightsFrom, chunkFrom: chunkFrom)
    }
  }

  private static func prepare(
    _ src: Source, into directory: URL, layout: Layout,
    images: Images,
    policyOnNeuralEngine: Bool,
    prescaleLayerNorm: Bool,
    visionWeightLimit: Int64?,
    cacheKey: (String) -> String,
    progress: ((Double) -> Void)?,
    probes probeRequest: ProbeRequest? = nil,
    experiments: Set<Experiment> = [],
    externalWeightsFrom: Int64,
    chunkFrom: Int64
  ) throws -> Report {
    var (model, g) = try Decode.preparable(src)

    let stripped = try Patches.stripTinygradOps(&g, &model.opsets)
    // Not for the Hexagon NPU either: kept uint8 there (carrot.38-test), the
    // image queue's Slice, Concat and Gather left the NPU for the CPU, and
    // N16 ran in 39.7 ms a frame instead of 33.5, further from the CPU's.
    let retyped = Patches.needsPatch(g) && images != .uint8
    if retyped {
      try Patches.patchUint8Inputs(&g)
      if images == .cast {
        _ = Patches.castFrameInput(&g, "new_img")
      }
    }
    var gathers = 0
    var gemms = 0
    var flatGelus = 0
    var layerScales = 0
    var tiles = 0
    var int8 = 0
    let plain = layout == .plain || layout == .plainSplit
    if !plain {
      gathers = try Patches.normalizeGatherIndices(&g, src)
      gemms = try Patches.gemmWithTransposedWeight(&g, src)
      if layout == .hexagonWhole && experiments.contains(.flatGelu) {
        flatGelus = Patches.flatElementwiseBetweenGemms(&g)
      }
      if layout == .hexagonWhole && experiments.contains(.foldLayerScale) {
        layerScales = try Patches.foldLayerScale(&g, src)
      }
      tiles = try Patches.expandToTile(&g, src)
    }
    var norms = 0
    var heads = 0
    var finiteMasks = 0
    var biasMasks = 0
    var visionNorms = 0
    var safeNorms = 0
    var guardedNorms = 0
    var gelus = 0
    var stateIO = 0
    // .hexagonWhole prescales its own below
    if (prescaleLayerNorm && layout != .hexagonWhole) || layout == .aneWhole {
      norms = try Patches.prescaleLayerNorm(&g)
    }
    if layout == .aneWhole {
      heads = try Patches.headsInFP32(&g, src)
    } else if layout == .hexagonWhole {
      // the native norm, fed a scaled input: the policy's by 1/8, the vision's
      // by 1/32 with its epsilon (carrot.15). The
      // fp16-safe norms of carrot.23 were no more exact on the NPU and made a
      // Snapdragon 8 Gen 2 run N16 in 55 ms instead of about 40.
      norms = try Patches.prescaleLayerNorm(&g)
      heads = try Patches.headsInFP32(&g, src)
      if !experiments.contains(.noVisionPrescale) {
        visionNorms = try Patches.prescaleVisionLayerNorm(&g, src, fold: experiments.contains(.foldVisionPrescale))
      }
      if experiments.contains(.policyNormGuard) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g)
      } else if experiments.contains(.normGuard224) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g, fixedPeak: 224)
      } else if experiments.contains(.normGuard224One) {
        guardedNorms = Patches.guardPolicyPrescale(&g, peak: 224)
      } else if experiments.contains(.normGuard128One) {
        guardedNorms = Patches.guardPolicyPrescale(&g, peak: 128)
      } else if experiments.contains(.normGuardRes224) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g, fixedPeak: 224, only: .residual)
      } else if experiments.contains(.normGuardHot224) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g, fixedPeak: 224, only: .named(Patches.n16HotNorms))
      } else if experiments.contains(.normGuardHot192) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g, fixedPeak: 192, only: .named(Patches.n16HotNorms))
      } else if experiments.contains(.normGuardHot240) {
        guardedNorms = Patches.guardPolicyLayerNorm(&g, fixedPeak: 240, only: .named(Patches.n16HotNorms))
      }
      if experiments.contains(.safeNorms) {
        safeNorms = Patches.safeLayerNorm(&g)
      }
      stateIO = Patches.fp16StateIO(&g)
      // Not Patches.tanhGelu: QNN runs the native Gelu well. On a Snapdragon
      // 8 Gen 2 the tanh form took Light Speed 2 from 84 M NPU cycles a run
      // to 168 M (33.4 ms to 39.3 ms a frame) and twice as far from the CPU.
    }
    // `.aneWhole` has upstream's own rewrite of the masks, below
    if layout == .hexagonWhole {
      biasMasks = try Patches.additiveSoftmaxMasks(&g, src)
      finiteMasks = try Patches.finiteSoftmaxMasks(&g, src)
    }
    if layout == .hexagonWhole && experiments.contains(.int8) {
      int8 = try Patches.int8Weights(&g, src)
    }
    var probed: [(name: String, op: String)] = []
    if let probeRequest {
      probed = Patches.addProbes(&g, probeRequest)
    }
    var masks = 0
    var folds = 0
    var slices = 0
    var sources = 0
    if policyOnNeuralEngine, !plain {
      masks = try Patches.maskedFillAsAdd(&g, src)
      folds = Patches.foldMatMulAxes(&g)
      sources = try Patches.sliceOfConcatAsInput(&g, src)
      slices = try Patches.constantGathersAsSlices(&g, src)
    }
    model.graph = g

    var halved = 0
    var parts: [(name: String, model: Model)]
    var chunked = false
    switch layout {
    case .split:
      let (vision, wholePolicy) = try Split.visionPolicy(model)
      var policy = wholePolicy
      if policyOnNeuralEngine, var policyGraph = policy.graph {
        halved = Patches.floatEdgesAsFP16(&policyGraph)
        policy.graph = policyGraph
      }
      let pieces = try visionWeightLimit.map { try Split.chunks(vision, limit: $0) } ?? [vision]
      parts = pieces.enumerated().map { ($0.offset == 0 ? "vision" : "vision\($0.offset + 1)", $0.element) } + [("policy", policy)]
    case .plainSplit:
      let (vision, policy) = try Split.visionPolicy(model)
      parts = [("vision", vision), ("policy", policy)]
    case .hexagonWhole:
      // carrot.57 kept onnxruntime's copy of a 1.76 GB model off the heap, and
      // QNN's compile alone still took the Tab S9 Ultra's 5 GB free to 0.4 GB
      // and Android ended the app (LOW_MEMORY). In chunks of about
      // `chunkWeights`, compiled one at a time, it holds a chunk's share.
      let weights = g.initializers.reduce(Int64(0)) { $0 + Int64($1.raw?.count ?? 0) }
      let count = weights < chunkFrom ? 1 : experiments.contains(.chunks3) ? 3 : Int((weights + chunkWeights - 1) / chunkWeights)
      // A forecast merged onto the driving model is a chunk of its own, the
      // last one, and the driving model is cut as it would be alone.
      let merged = probeRequest == nil && !experiments.contains(.mergedWhole) ? try Split.merged(model) : nil
      let chunks = try Split.chunks(merged?.driving ?? model, count: count) + (merged.map { [$0.forecast] } ?? [])
      chunked = chunks.count > 1
      parts = chunked ? chunks.enumerated().map { (chunkName($0.offset), $0.element) } : [("model", model)]
    case .whole, .aneWhole, .plain:
      parts = [("model", model)]
    }
    for i in parts.indices where !plain {
      // _with_cache_key: any key already there goes, the part's own is added last.
      parts[i].model.props.removeAll { $0.key == cacheKeyProp || $0.key == "CACHE_KEY" }
      parts[i].model.props.append(Prop(raw: nil, key: cacheKeyProp, value: cacheKey(parts[i].name)))
    }
    // The Hexagon NPU's compile is onnxruntime and QNN in the app's own
    // process. With a 1.76 GB model's weights inside model.onnx, onnxruntime
    // held all of them on the heap (1715 MB measured with 1.29.0) beside QNN's
    // copy and the compiled context, and 12 GB phones died compiling it
    // (Fold 7 and Tab S9 Ultra, BMRLNAP v3). In a file of their own,
    // onnxruntime maps them instead (40 MB on the heap). The graph and the
    // weights stay byte for byte the same; smaller models keep one file.
    // Chunks keep theirs beside them too, whatever their size.
    let external = layout == .hexagonWhole ? (chunked ? 0 : externalWeightsFrom) : nil
    let reported = try write(parts, src, into: directory, externalFrom: external, progress: progress)
    var report = Report(
      stripped: stripped, retypedImages: retyped, gathers: gathers, gemms: gemms, tiles: tiles,
      norms: norms, heads: heads, masks: masks, folds: folds, slices: slices, sources: sources, halved: halved, parts: reported)
    report.finiteMasks = finiteMasks
    report.biasMasks = biasMasks
    report.visionNorms = visionNorms
    report.safeNorms = safeNorms
    report.guardedNorms = guardedNorms
    report.gelus = gelus
    report.stateIO = stateIO
    report.int8Weights = int8
    report.flatGelus = flatGelus
    report.layerScales = layerScales
    report.probes = probed
    return report
  }

  /// A part whose initializers' raw_data add up to this many bytes or more
  /// keeps them in `<name>.onnx.data` beside it, for the Hexagon NPU's layout.
  /// carrot.57 set 1 GiB for the 1.76 GB models; the ~800 MB ones (N16, N16
  /// KR, LS2 Nav) then kept theirs on onnxruntime's heap through QNN's compile:
  /// an 8 GB tablet (Lenovo TB378FC, 7.3 GB) went from 4.3 GB free to 0.7 GB at
  /// 20 s with the app at 2.0 GB, and 8 GB phones were ended there (carrot.66).
  public static let externalWeightsFrom: Int64 = 256 << 20

  /// A model with this many bytes of weights or more goes to the Hexagon NPU
  /// in chunks (`Split.chunks`) of about `chunkWeights` each.
  public static let chunkFrom: Int64 = 1 << 30
  public static let chunkWeights: Int64 = 512 << 20

  /// On a device with less than `lowMemoryTotal` of RAM (8 GB phones and
  /// tablets report about 7.3 GB), models from `lowMemoryChunkFrom` go in
  /// chunks too: N16's 814 MB in two of about 400 MB, so QNN's compile holds
  /// half of it at a time. 12 GB devices keep one piece and one NPU call.
  public static let lowMemoryTotal: Int64 = 10 << 30
  public static let lowMemoryChunkFrom: Int64 = 600 << 20

  /// `chunkFrom` for a device with `total` bytes of RAM (nil: unknown).
  public static func chunkFrom(deviceMemory total: Int64?) -> Int64 {
    guard let total, total > 0, total < lowMemoryTotal else { return chunkFrom }
    return lowMemoryChunkFrom
  }

  /// `chunkFrom` for this device, from /proc/meminfo's MemTotal.
  public static var deviceChunkFrom: Int64 { chunkFrom(deviceMemory: deviceMemoryTotal()) }

  /// The front vector world's camera input: N16 with its obstacle detector
  /// and object head merged in (n16_fvw*), a 544x960 branch beside the trunk.
  public static let frontVectorWorldInput = "fvw_img"

  /// `chunkFrom` for a model with these graph inputs: one with the front
  /// vector world goes to the Hexagon NPU in chunks from `lowMemoryChunkFrom`
  /// on every device. n16_fvw2 (956 MB of weights, under a 12 GB device's
  /// 1 GiB) in one piece failed QNN's finalize with 1002, QNN's memory
  /// allocation error, twice on a Galaxy Tab S9 Ultra (carrot.80), where N16
  /// alone (811 MB) compiles. In two chunks, cut at the vision trunk's end,
  /// each compiled for the V73 on a PC (QNN 2.53: 489 and 391 MB contexts).
  public static func chunkFrom(_ base: Int64, inputs: [String]) -> Int64 {
    inputs.contains(frontVectorWorldInput) ? min(base, lowMemoryChunkFrom) : base
  }

  /// `chunkFrom` for `model` on this device: `deviceChunkFrom`, lower for a
  /// model `chunkFrom(_:inputs:)` takes in chunks sooner. A model whose
  /// inputs cannot be read keeps the device's.
  public static func deviceChunkFrom(model: URL) -> Int64 {
    let inputs = (try? OnnxMeta.read(contentsOf: model))?.inputs.map(\.name) ?? []
    return chunkFrom(deviceChunkFrom, inputs: inputs)
  }

  /// The device's RAM in bytes from /proc/meminfo, or nil where there is none.
  public static func deviceMemoryTotal(_ meminfo: String = "/proc/meminfo") -> Int64? {
    guard let text = try? String(contentsOfFile: meminfo, encoding: .utf8) else { return nil }
    for line in text.split(separator: "\n") where line.hasPrefix("MemTotal:") {
      let kb = line.dropFirst("MemTotal:".count).split(whereSeparator: { $0 == " " || $0 == "\t" }).first.flatMap { Int64($0) }
      return kb.map { $0 * 1024 }
    }
    return nil
  }

  /// "chunk1", "chunk2", ...: the parts of a chunked model, run in that order.
  public static func chunkName(_ index: Int) -> String { "chunk\(index + 1)" }

  /// Whether `name` is a chunk's part name.
  public static func isChunk(_ name: String) -> Bool {
    name.hasPrefix("chunk") && Int(name.dropFirst(5)) != nil
  }

  /// A tensor's raw_data this short stays inline, as onnx's
  /// convert_model_to_external_data leaves tensors under its size_threshold.
  static let externalTensorFrom = 1024

  /// Each tensor's offset in the data file is a multiple of this, a page on
  /// any phone, so onnxruntime can map it where it lies.
  static let externalAlignment = 16384

  /// The name of a part's external data file, beside `<name>.onnx`.
  public static func externalDataName(_ part: String) -> String { "\(part).onnx.data" }

  /// Moves the raw_data of every initializer at least `externalTensorFrom`
  /// long into one data stream, each at an aligned offset, and points the
  /// tensors at it. Returns the model left and the stream.
  static func externalize(_ model: Model, location: String, _ src: Source) -> (model: Model, data: Encoded) {
    var model = model
    var data = Encoded()
    for i in model.graph!.initializers.indices {
      guard let raw = model.graph!.initializers[i].raw, raw.count >= externalTensorFrom else { continue }
      let pad = (externalAlignment - data.count % externalAlignment) % externalAlignment
      data.bytes(repeatElement(UInt8(0), count: pad))
      let offset = data.count
      Encode.data(raw, &data, src)
      model.graph!.initializers[i].raw = nil
      model.graph!.initializers[i].movedTo = Tensor.ExternalData(location: location, offset: offset, length: raw.count)
    }
    return (model, data)
  }

  /// Encodes each part and streams it to `<name>.onnx` in `directory`, a part
  /// with `externalFrom` bytes of weights or more with them in
  /// `<name>.onnx.data`; on a failure, the files already written go.
  private static func write(
    _ parts: [(name: String, model: Model)], _ src: Source, into directory: URL, externalFrom: Int64? = nil, progress: ((Double) -> Void)?
  ) throws -> [Part] {
    let encoded = parts.map { part in
      let weights = part.model.graph!.initializers.reduce(Int64(0)) { $0 + Int64($1.raw?.count ?? 0) }
      if let externalFrom, weights >= externalFrom {
        let (model, data) = externalize(part.model, location: externalDataName(part.name), src)
        return (name: part.name, bytes: Encode.model(model, src), data: Optional(data), weights: weights)
      }
      return (name: part.name, bytes: Encode.model(part.model, src), data: nil as Encoded?, weights: weights)
    }
    let total = max(1, encoded.reduce(0) { $0 + $1.bytes.count + ($1.data?.count ?? 0) })

    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    var done = 0
    var written: [URL] = []
    var reported: [Part] = []
    do {
      for part in encoded {
        var dataURL: URL?
        if let data = part.data {
          let url = directory.appendingPathComponent(externalDataName(part.name))
          written.append(url)
          let base = done
          try PartWriter.write(data, src, to: url) { bytes in
            progress?(Double(base + bytes) / Double(total))
          }
          done += data.count
          dataURL = url
        }
        let url = directory.appendingPathComponent("\(part.name).onnx")
        written.append(url)
        let base = done
        try PartWriter.write(part.bytes, src, to: url) { bytes in
          progress?(Double(base + bytes) / Double(total))
        }
        done += part.bytes.count
        reported.append(Part(name: part.name, url: url, weightBytes: part.weights, dataURL: dataURL))
      }
    } catch {
      for url in written {
        try? FileManager.default.removeItem(at: url)
      }
      throw error
    }
    progress?(1.0)
    return reported
  }
}

// MARK: writing a part

/// Streams an encoded model to a file: owned bytes through a 1 MB buffer,
/// weights straight from the mapped source, transposed and widened weights a
/// block at a time.
final class PartWriter {
  private static let bufferSize = 1 << 20
  /// Weights go to the file in pieces of this size, so progress moves.
  private static let chunkSize = 8 << 20
  /// A transposed or widened weight is produced this many bytes at a time, at most.
  private static let blockSize = 4 << 20

  private let handle: FileHandle
  private var buffer: [UInt8] = []
  private var written = 0
  private let onWrite: (Int) -> Void

  private init(url: URL, onWrite: @escaping (Int) -> Void) throws {
    guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
      throw OnnxError("could not create \(url.path)")
    }
    handle = try FileHandle(forWritingTo: url)
    buffer.reserveCapacity(PartWriter.bufferSize)
    self.onWrite = onWrite
  }

  static func write(_ encoded: Encoded, _ src: Source, to url: URL, onWrite: @escaping (Int) -> Void) throws {
    let writer = try PartWriter(url: url, onWrite: onWrite)
    do {
      for piece in encoded.allPieces {
        switch piece {
        case .bytes(let b): try b.withUnsafeBytes { try writer.write($0) }
        case .source(let r): try writer.write(src.slice(r))
        case .transposed(let t): try writer.transpose(t, src)
        case .widened(let w): try writer.widen(w, src)
        }
      }
      try writer.flush()
      try writer.handle.close()
    } catch {
      try? writer.handle.close()
      throw error
    }
    guard writer.written == encoded.count else {
      throw OnnxError("wrote \(writer.written) bytes of \(url.lastPathComponent) where \(encoded.count) were planned")
    }
  }

  private func write(_ bytes: UnsafeRawBufferPointer) throws {
    if buffer.count + bytes.count <= PartWriter.bufferSize {
      buffer.append(contentsOf: bytes)
      return
    }
    try flush()
    if bytes.count < PartWriter.bufferSize {
      buffer.append(contentsOf: bytes)
      return
    }
    var offset = 0
    while offset < bytes.count {
      let n = min(PartWriter.chunkSize, bytes.count - offset)
      try handle.write(contentsOf: UnsafeRawBufferPointer(rebasing: bytes[offset..<(offset + n)]))
      offset += n
      written += n
      onWrite(written)
    }
  }

  private func flush() throws {
    guard !buffer.isEmpty else { return }
    try handle.write(contentsOf: buffer)
    written += buffer.count
    buffer.removeAll(keepingCapacity: true)
    onWrite(written)
  }

  /// Each produced band goes to `sink`: the file, or the widening.
  private func transpose(_ t: Transpose, _ src: Source, sink: ((UnsafeRawBufferPointer) throws -> Void)? = nil) throws {
    switch t.elements {
    case .source(let r):
      try transpose(src.slice(r), t, sink: sink)
    case .owned(let bytes):
      try bytes.withUnsafeBytes { try transpose($0, t, sink: sink) }
    case .typed(let tensor):
      // Only this one weight is decoded, and it goes when this returns.
      let bytes = try Elements.littleEndian(tensor, src)
      try bytes.withUnsafeBytes { try transpose($0, t, sink: sink) }
    }
  }

  /// Output rows j0..<j1 of a band, `rows` elements each, times scale[j], in
  /// fp32 and rounded back: what numpy's (w.astype(float32) * s).astype(w.dtype) gives.
  static func scaleRows(
    _ band: UnsafeMutableRawPointer, rows: Int, from j0: Int, to j1: Int, _ scale: [Float], elementSize: Int
  ) throws {
    guard scale.count >= j1 else { throw OnnxError("a row scale has \(scale.count) values where \(j1) rows need one") }
    switch elementSize {
    case 2:
      let p = band.assumingMemoryBound(to: UInt16.self)
      for r in 0..<(j1 - j0) {
        let s = scale[j0 + r]
        for k in 0..<rows {
          let i = r * rows + k
          p[i] = Float16(Float(Float16(bitPattern: UInt16(littleEndian: p[i]))) * s).bitPattern.littleEndian
        }
      }
    case 4:
      let p = band.assumingMemoryBound(to: UInt32.self)
      for r in 0..<(j1 - j0) {
        let s = scale[j0 + r]
        for k in 0..<rows {
          let i = r * rows + k
          p[i] = (Float(bitPattern: UInt32(littleEndian: p[i])) * s).bitPattern.littleEndian
        }
      }
    default:
      throw OnnxError("a row scale on \(elementSize)-byte elements")
    }
  }

  /// Writes the [cols, rows] transpose of a row-major [rows, cols] matrix, a
  /// block of output rows at a time. Each block reads a narrow column band
  /// of every source row, so the reads stay sequential within a row.
  private func transpose(_ elements: UnsafeRawBufferPointer, _ t: Transpose, sink: ((UnsafeRawBufferPointer) throws -> Void)?) throws {
    let rows = t.rows
    let cols = t.cols
    let size = t.elementSize
    guard elements.count == t.byteCount else {
      throw OnnxError("a weight has \(elements.count) bytes where [\(rows), \(cols)] needs \(t.byteCount)")
    }
    guard rows > 0, cols > 0, let from = elements.baseAddress else { return }
    let rowBytes = rows * size
    let band = max(1, min(cols, PartWriter.blockSize / rowBytes))
    var scratch = [UInt8](repeating: 0, count: band * rowBytes)
    try flush()
    try scratch.withUnsafeMutableBytes { scratchBytes in
      let to = scratchBytes.baseAddress!
      var j0 = 0
      while j0 < cols {
        let j1 = min(cols, j0 + band)
        switch size {
        case 1: PartWriter.transposeBand(UInt8.self, from, to, rows, cols, j0, j1)
        case 2: PartWriter.transposeBand(UInt16.self, from, to, rows, cols, j0, j1)
        case 4: PartWriter.transposeBand(UInt32.self, from, to, rows, cols, j0, j1)
        case 8: PartWriter.transposeBand(UInt64.self, from, to, rows, cols, j0, j1)
        default:
          for i in 0..<rows {
            for j in j0..<j1 {
              (to + ((j - j0) * rows + i) * size).copyMemory(from: from + (i * cols + j) * size, byteCount: size)
            }
          }
        }
        if let scale = t.rowScale {
          try PartWriter.scaleRows(to, rows: rows, from: j0, to: j1, scale, elementSize: size)
        }
        let n = (j1 - j0) * rowBytes
        let band = UnsafeRawBufferPointer(start: to, count: n)
        if let sink {
          try sink(band)
        } else {
          try handle.write(contentsOf: band)
          written += n
          onWrite(written)
        }
        j0 = j1
      }
    }
  }

  private func widen(_ w: Widen, _ src: Source) throws {
    switch w.elements {
    case .source(let r):
      try widen(src.slice(r), w.sourceByteCount)
    case .owned(let bytes):
      try bytes.withUnsafeBytes { try widen($0, w.sourceByteCount) }
    case .typed(let tensor):
      let bytes = try Elements.littleEndian(tensor, src)
      try bytes.withUnsafeBytes { try widen($0, w.sourceByteCount) }
    case .transposed(let t):
      guard t.byteCount == w.sourceByteCount, t.elementSize == 2 else {
        throw OnnxError("a weight has \(t.byteCount) bytes where its fp32 copy expects \(w.sourceByteCount)")
      }
      try flush()
      try transpose(t, src) { band in try self.widen(band, band.count) }
    }
  }

  /// Writes the fp32 of `expected` bytes of little-endian fp16, a band at a time.
  private func widen(_ elements: UnsafeRawBufferPointer, _ expected: Int) throws {
    guard elements.count == expected else {
      throw OnnxError("a weight has \(elements.count) bytes where its fp32 copy expects \(expected)")
    }
    guard elements.count > 0, let from = elements.baseAddress else { return }
    let count = elements.count / 2
    let band = max(1, min(count, PartWriter.blockSize / 4))
    var scratch = [UInt8](repeating: 0, count: band * 4)
    try flush()
    try scratch.withUnsafeMutableBytes { scratchBytes in
      let to = scratchBytes.baseAddress!
      var i0 = 0
      while i0 < count {
        let i1 = min(count, i0 + band)
        PartWriter.widenBand(from + i0 * 2, to, i1 - i0)
        let n = (i1 - i0) * 4
        try handle.write(contentsOf: UnsafeRawBufferPointer(start: to, count: n))
        written += n
        onWrite(written)
        i0 = i1
      }
    }
  }

  /// `count` little-endian fp16 values at `from` as little-endian fp32 at
  /// `to`: numpy's `astype(np.float32)`, which is exact. Subnormals widen to
  /// normals, an infinity stays one, and a NaN keeps its payload shifted up
  /// 13 bits with the quiet bit set, as numpy's cast does on Apple silicon.
  @inline(__always)
  static func widenBand(_ from: UnsafeRawPointer, _ to: UnsafeMutableRawPointer, _ count: Int) {
    for i in 0..<count {
      let bits = UInt16(littleEndian: from.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
      let value = Float(Float16(bitPattern: bits))
      to.storeBytes(of: value.bitPattern.littleEndian, toByteOffset: i * 4, as: UInt32.self)
    }
  }

  @inline(__always)
  private static func transposeBand<T: FixedWidthInteger>(
    _: T.Type, _ from: UnsafeRawPointer,
    _ to: UnsafeMutableRawPointer,
    _ rows: Int, _ cols: Int, _ j0: Int, _ j1: Int
  ) {
    let size = MemoryLayout<T>.size
    // The source may sit at any offset in the file, so its loads are unaligned.
    for i in 0..<rows {
      let row = from + i * cols * size
      for j in j0..<j1 {
        let value = row.loadUnaligned(fromByteOffset: j * size, as: T.self)
        to.storeBytes(of: value, toByteOffset: ((j - j0) * rows + i) * size, as: T.self)
      }
    }
  }
}
