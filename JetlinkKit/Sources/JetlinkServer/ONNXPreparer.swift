import Foundation
import JetlinkONNX

/// What a model preparation produced: the parts to run as a chain, in order.
public struct PreparedModel: Sendable {
  public struct Part: Sendable {
    public let name: String
    public let file: String
    public let weightBytes: Int64

    public init(name: String, file: String, weightBytes: Int64) {
      self.name = name
      self.file = file
      self.weightBytes = weightBytes
    }
  }

  public let parts: [Part]
  public let summary: String

  public init(parts: [Part], summary: String) {
    self.parts = parts
    self.summary = summary
  }
}

/// Reads and rewrites ONNX: what JetlinkONNX does, behind a seam so the
/// server builds and tests without it.
public protocol ModelPreparer: Sendable {
  func readSpec(model: URL, sha256: String, nbytes: Int64, frameSkip: Int) throws -> ModelSpec
  /// Writes the parts into `directory` in the device's layout, with the
  /// rewrites the Neural Engine needs to take the policy when it runs there,
  /// the policy's LayerNormalizations prescaled for fp16 when asked, and the
  /// vision trunk in pieces of at most `visionWeightLimit` weight
  /// bytes when one is given.
  func prepare(
    model: URL, into directory: URL, layout: CoreMLPreparation.Layout, policyOnNeuralEngine: Bool,
    prescaleLayerNorm: Bool, visionWeightLimit: Int64?, cacheKey: @escaping (String) -> String
  ) throws -> PreparedModel
  /// The same preparer trying these on the Hexagon NPU (the test app's).
  func with(experiments: Set<CoreMLPreparation.Experiment>) -> any ModelPreparer
}

extension ModelPreparer {
  public func with(experiments: Set<CoreMLPreparation.Experiment>) -> any ModelPreparer { self }
}

/// The server's reading and preparing of an ONNX, through JetlinkONNX: the
/// spec from the graph's inputs, outputs and output_slices, and the CoreML
/// preparation the Python backend does, streamed from a mapped file.
public struct ONNXPreparer: ModelPreparer {
  /// What a test build tries on the Hexagon NPU (`CoreMLPreparation.Experiment`).
  public let experiments: Set<CoreMLPreparation.Experiment>

  public init(experiments: Set<CoreMLPreparation.Experiment> = []) {
    self.experiments = experiments
  }

  public func with(experiments: Set<CoreMLPreparation.Experiment>) -> any ModelPreparer {
    ONNXPreparer(experiments: experiments)
  }

  public func readSpec(model: URL, sha256: String, nbytes: Int64, frameSkip: Int) throws -> ModelSpec {
    let meta = try OnnxMeta.read(contentsOf: model)
    return ModelSpec(
      sha256: sha256,
      nbytes: nbytes,
      frameSkip: frameSkip,
      inputShapes: meta.inputs.map { NamedShape($0.name, $0.dims.map { Int($0) }) },
      outputShapes: meta.outputs.map { NamedShape($0.name, $0.dims.map { Int($0) }) },
      outputSlices: try meta.outputSlices().map { NamedSlice($0.name, start: $0.start, stop: $0.stop) },
      checkpoint: meta.modelCheckpoint)
  }

  public func prepare(
    model: URL, into directory: URL, layout: CoreMLPreparation.Layout, policyOnNeuralEngine: Bool,
    prescaleLayerNorm: Bool, visionWeightLimit: Int64?, cacheKey: @escaping (String) -> String
  ) throws -> PreparedModel {
    let report = try CoreMLPreparation.prepare(
      source: model, into: directory, layout: layout, policyOnNeuralEngine: policyOnNeuralEngine,
      prescaleLayerNorm: prescaleLayerNorm, visionWeightLimit: visionWeightLimit, cacheKey: cacheKey,
      experiments: experiments, chunkFrom: CoreMLPreparation.deviceChunkFrom(model: model))
    var summary =
      "stripped \(report.stripped) tinygrad op(s), \(report.retypedImages ? "images retyped to fp16" : "inputs left as declared"), "
      + "\(report.gathers) negative Gather index(es) normalized, \(report.gemms) MatMul+Add rewritten as Gemm(transB=1), \(report.tiles) Expand(s) as Tile"
    if layout == .hexagonWhole {
      summary += "; for the whole Hexagon NPU: \(report.norms) policy LayerNormalization(s) prescaled, \(report.visionNorms) vision LayerNormalization(s) prescaled with their epsilon, \(report.stateIO) state queue(s) fp16 at the edge, \(report.int8Weights) weight(s) int8, \(report.guardedNorms) policy norm(s) row-guarded, \(report.safeNorms) norm(s) in fp16-safe form, \(report.heads) vision head node(s) in fp32, \(report.biasMasks) constant Softmax mask(s) as an fp16 bias, \(report.finiteMasks) Softmax mask fill(s) made finite"
    }
    if report.flatGelus > 0 {
      summary += "; \(report.flatGelus) Gelu(s) between two Gemms without their reshapes"
    }
    if report.layerScales > 0 {
      summary += "; \(report.layerScales) layer scale(s) taken into fc2"
    }
    if report.parts.count > 1, report.parts.allSatisfy({ CoreMLPreparation.isChunk($0.name) }) {
      summary += "; in \(report.parts.count) chunks of "
        + report.parts.map { String(format: "%.0f MB", Double($0.weightBytes) / 1e6) }.joined(separator: ", ")
        + ", their weights beside each"
    } else {
      for part in report.parts {
        if let data = part.dataURL {
          summary += "; \(part.name)'s weights in \(data.lastPathComponent) for onnxruntime to map"
        }
      }
    }
    if report.norms > 0 && layout != .hexagonWhole {
      summary += "; \(report.norms) policy LayerNormalization(s) prescaled for fp16"
    }
    if layout == .aneWhole {
      summary += "; \(report.heads) vision head node(s) in fp32 for the whole Neural Engine"
    }
    if policyOnNeuralEngine {
      summary +=
        "; for the policy on the Neural Engine: \(report.masks) attention mask(s) as Add, \(report.folds) MatMul(s) folded to three axes, "
        + "\(report.slices) constant Gather(s) as Slice, \(report.sources) Slice(s) of a Concat read from its input, \(report.halved) policy input(s) and output(s) as fp16"
    }
    let vision = report.parts.filter { $0.name.hasPrefix("vision") }
    if vision.count > 1 {
      summary +=
        "; the vision trunk in \(vision.count) pieces for the Neural Engine, "
        + vision.map { "\($0.weightBytes / 1_000_000) MB" }.joined(separator: ", ")
    }
    return PreparedModel(
      parts: report.parts.map { PreparedModel.Part(name: $0.name, file: $0.url.lastPathComponent, weightBytes: $0.weightBytes) },
      summary: summary)
  }
}
