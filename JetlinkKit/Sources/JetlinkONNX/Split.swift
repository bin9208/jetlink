import Foundation

/// onnx_patch.split_vision_policy: the graph cut where the image-only trunk
/// ends, as (vision, policy), each part made the way
/// `onnx.utils.Extractor.extract_model` makes it.
public enum Split {
  static func visionPolicy(_ model: Model) throws -> (vision: Model, policy: Model) {
    guard let g = model.graph else { throw OnnxError("the model has no graph") }
    let mask = try visionMask(g)
    var made = Set<String>()
    for (node, vision) in zip(g.nodes, mask) where vision {
      made.formUnion(node.outputs)
    }
    let policyNodes = zip(g.nodes, mask).filter { !$0.1 }.map(\.0)
    let images = g.inputs.map(\.key).filter(Patches.imageInputs.contains)
    let others = g.inputs.map(\.key).filter { !Patches.imageInputs.contains($0) }
    if policyNodes.contains(where: { $0.inputs.contains(where: images.contains) }) {
      throw OnnxError("a policy node reads the image inputs directly; the graph has no clean vision trunk")
    }
    var handedSet = Set<String>()
    for node in policyNodes {
      handedSet.formUnion(node.inputs.filter(made.contains))
    }
    let handed = handedSet.sorted(by: pyLess)
    guard !handed.isEmpty else {
      throw OnnxError("nothing crosses from the vision trunk to the policy")
    }
    let ends = trunkEnd(g, mask, images: images, handed: handed).map { [$0] } ?? handed
    let outputs = g.outputs.map(\.key)

    // The hand-off tensors become graph inputs and outputs, which need a type
    // and a fixed shape. Python runs onnx's shape inferrer for one the export
    // does not record; there is none here.
    let typed = Set((g.inputs + g.valueInfo + g.outputs).filter { $0.shape != nil }.map(\.key))
    if let missing = ends.first(where: { !typed.contains($0) }) {
      throw OnnxError("the export records no shape for \(missing); this model cannot be prepared on iPhone or iPad")
    }

    let extractor = try Extractor(model)
    let vision = try extractor.extract(inputs: images, outputs: ends + outputs.filter(made.contains))
    let policy = try extractor.extract(inputs: ends + others, outputs: outputs.filter { !made.contains($0) })
    return (vision, policy)
  }

  /// The model in `count` chunks run one after the other, cut inside the
  /// vision trunk where a single tensor alone crosses (a block's output),
  /// each cut where the weights read so far come nearest an equal share.
  /// Chunk i reads the cut before it and the graph inputs its outputs reach
  /// back to, and gives the cut after it and any graph output it makes; the last
  /// holds the rest of the trunk and the policy. Fewer chunks when the trunk
  /// has fewer such places; one when it has none.
  ///
  /// For the Hexagon NPU: QNN compiles a 1.76 GB model in one piece with
  /// more memory than a 12 GB phone has free, and a chunk at a time with a
  /// share of it. The nodes, their order and the weights are the model's.
  static func chunks(_ model: Model, count: Int) throws -> [Model] {
    guard count > 1, let g = model.graph else { return [model] }
    let cuts = chunkCuts(g, count: count)
    guard !cuts.isEmpty else { return [model] }
    let extractor = try Extractor(model)
    let graphInputs = g.inputs.map(\.key)
    let graphOutputs = g.outputs.map(\.key)
    var producedAt: [String: Int] = [:]
    for (k, node) in g.nodes.enumerated() {
      for name in node.outputs where !name.isEmpty { producedAt[name] = k }
    }
    let graphInputSet = Set(graphInputs)
    var models: [Model] = []
    var start = 0
    var previous: String?
    var anyReached = Set<String>()
    let spans = cuts.map { ($0.index, Optional($0.tensor)) } + [(g.nodes.count - 1, nil)]
    for (idx, (end, tensor)) in spans.enumerated() {
      let made = graphOutputs.filter { producedAt[$0].map { (start...end).contains($0) } ?? false }
      let outputs = (tensor.map { [$0] } ?? []) + made
      // The graph inputs the chunk's outputs reach back to, past the cut
      // before: a node that works on graph inputs alone (a queue's Slice
      // and Cast) is made again in each chunk that reads it, wherever it
      // sits in the graph's order.
      var reached = Set<String>()
      var seen = Set<String>()
      var stack = outputs
      while let name = stack.popLast() {
        guard seen.insert(name).inserted, name != previous else { continue }
        if graphInputSet.contains(name) {
          reached.insert(name)
        } else if let k = producedAt[name] {
          stack.append(contentsOf: g.nodes[k].inputs.filter { !$0.isEmpty })
        }
      }
      anyReached.formUnion(reached)
      // Preserve graph inputs no chunk reached (e.g. a declared `navigation`
      // input unused by a map-only model) on the last chunk so the chunked
      // engine still exposes every input the model spec declares.
      let keepUnused = idx == spans.count - 1
      let inputs =
        (previous.map { [$0] } ?? [])
        + graphInputs.filter { reached.contains($0) || (keepUnused && !anyReached.contains($0)) }
      models.append(try extractor.extract(inputs: inputs, outputs: outputs))
      previous = tensor
      start = end + 1
    }
    return models
  }

  /// The names a model merged onto N16 (or N16 KR NOO2) gives the nodes and
  /// the state inputs of its route forecast, `n16_noo2_intent*`.
  public static let mergedPrefix = "intent_"
  public static let mergedStatePrefix = "state_intent_"

  /// The names a driving model with a second copy of some of its layers and a
  /// gate between the two (N16 KR xC25, export_gated.py) gives the copy's
  /// nodes and tensors, and the gate's.
  static let copySuffix = "__B"
  static let gatePrefix = "gate_"

  /// The copied-branch models by the start of their SHA-256: an app before
  /// carrot.92 compiled them in one piece.
  public static let copiedModels: Set<String> = ["d4111c9dccfb5f71"]

  /// A driving model with the route forecast merged onto it, as (the driving
  /// model, the forecast), run one after the other; nil for any other model.
  ///
  /// For the Hexagon NPU: QNN 2.42 (onnxruntime 1.29's) compiling both in one
  /// graph computes the driving model itself wrong. Simulated for the V73 on a
  /// PC, n16_noo2_intent_steer2's steering output came out 0.2 off on each of
  /// three frames and the plan up to 13 cm off at 40 m, where N16 KR NOO2
  /// alone stays within 0.03 and 3 cm, and the two parts apart within 0.01
  /// and 1 cm. In QNN 2.53 the one graph is right too.
  ///
  /// The forecast's part is its own nodes (`mergedPrefix`), those that read
  /// its states, and all that read what those make (the assist on `outputs`).
  /// What crosses needs a recorded type and shape; a Cast's is its input's
  /// shape. The maker of any other goes into the forecast's part too.
  ///
  /// A model with a copied branch (`copySuffix`) is cut the same way, for the
  /// same reason: the copy, the gate and all that reads them (the end of
  /// `outputs` and the queues filled from it) are the second part. A part
  /// that reads a piece of a queue cuts it for itself (`queuePieces`), so
  /// N16's 8 MB of features do not go from one to the other.
  ///
  /// A graph input neither part reads (the `navigation` of a map-only model)
  /// stays with the driving model: the spec declares it, and an engine
  /// without it does not load.
  static func merged(_ model: Model) throws -> (driving: Model, forecast: Model)? {
    guard let g = model.graph else { return nil }
    let copied = !g.inputs.contains { $0.key.hasPrefix(mergedStatePrefix) }
    if copied, !g.nodes.contains(where: { ($0.name ?? "").hasSuffix(copySuffix) }) { return nil }
    func own(_ name: String) -> Bool {
      copied ? name.contains(copySuffix) || name.hasPrefix(gatePrefix) : name.hasPrefix(mergedPrefix)
    }
    let initializers = Set(g.initializers.map(\.key))
    let scalars = Set(g.initializers.filter { $0.dims.isEmpty }.map(\.key))
    let remade = copied ? queuePieces(g) : []
    var types: [String: ValueInfo] = [:]
    for vi in g.valueInfo + g.inputs + g.outputs
    where vi.elemType != 0 && (vi.shape.map { $0.dims.allSatisfy { $0.value != nil } } ?? false) {
      types[vi.key] = vi
    }
    var added: [ValueInfo] = []
    for node in g.nodes where node.op == "Cast" && node.inputs.count == 1 && node.outputs.count == 1 {
      guard types[node.outputs[0]] == nil, let dims = types[node.inputs[0]]?.shape?.dims, let to = node.attribute("to")?.i else { continue }
      let vi = ValueInfo.tensor(node.outputs[0], Int32(to), dims.map { $0.value! })
      types[vi.key] = vi
      added.append(vi)
    }
    // The preparation's 1/8 before a norm both branches read: without a type
    // its Mul would take the driving model's own branch along to the copy's part.
    for node in g.nodes where copied && node.op == "Mul" && node.inputs.count == 2 && scalars.contains(node.inputs[1]) {
      guard let out = node.outputs.first, types[out] == nil, let x = types[node.inputs[0]], let dims = x.shape?.dims else { continue }
      let vi = ValueInfo.tensor(out, x.elemType, dims.map { $0.value! })
      types[vi.key] = vi
      added.append(vi)
    }

    var forecast = g.nodes.map { node in
      own(node.name ?? "") || node.outputs.contains(where: own) || node.inputs.contains { $0.hasPrefix(mergedStatePrefix) }
    }
    guard forecast.contains(true) else { return nil }
    var handed: [String] = []
    while true {
      // the graph is in topological order: one pass reaches every reader
      var made = Set<String>()
      for (k, node) in g.nodes.enumerated() {
        if !forecast[k], node.inputs.contains(where: made.contains) { forecast[k] = true }
        if forecast[k] { made.formUnion(node.outputs) }
      }
      var read = Set<String>()
      for (k, node) in g.nodes.enumerated() where forecast[k] { read.formUnion(node.inputs) }
      handed = []
      var moved = false
      for (k, node) in g.nodes.enumerated() where !forecast[k] {
        // a node on constants alone is made again in each part that reads it
        if node.inputs.allSatisfy({ $0.isEmpty || initializers.contains($0) }) { continue }
        let crossing = node.outputs.filter { !$0.isEmpty && read.contains($0) && !remade.contains($0) }
        if crossing.contains(where: { types[$0] == nil }) {
          forecast[k] = true
          moved = true
        } else {
          handed += crossing
        }
      }
      if !moved { break }
    }
    guard forecast.contains(false), !handed.isEmpty else { return nil }

    var typed = model
    typed.graph?.valueInfo += added.filter { handed.contains($0.key) }
    let extractor = try Extractor(typed)
    var madeBy: [String: Bool] = [:]
    for (k, node) in g.nodes.enumerated() { for name in node.outputs { madeBy[name] = forecast[k] } }
    let outputs = g.outputs.map(\.key)
    let everRead = Set(g.nodes.flatMap(\.inputs))
    func part(_ isForecast: Bool, _ crossing: [String]) throws -> Model {
      var reads = isForecast ? [] : Set(g.inputs.map(\.key)).subtracting(everRead)
      for (k, node) in g.nodes.enumerated() where forecast[k] == isForecast { reads.formUnion(node.inputs) }
      // and what makes those again, back to the graph's inputs
      for node in g.nodes.reversed() where node.outputs.contains(where: { remade.contains($0) && reads.contains($0) }) {
        reads.formUnion(node.inputs)
      }
      let inputs = (isForecast ? crossing : []) + g.inputs.map(\.key).filter(reads.contains)
      let gives = outputs.filter { madeBy[$0] == isForecast }
      return try extractor.extract(inputs: inputs, outputs: (isForecast ? [] : crossing.filter { !gives.contains($0) }) + gives)
    }
    return (try part(false, handed), try part(true, handed))
  }

  /// The state queues other than the images', and what is only cut, cast or
  /// laid out anew from them.
  static func queuePieces(_ g: Graph) -> Set<String> {
    let initializers = Set(g.initializers.map(\.key))
    let layoutOps: Set<String> = ["Slice", "Cast", "Identity", "Reshape", "Squeeze", "Unsqueeze", "Transpose"]
    var pieces = Set(g.inputs.map(\.key).filter { $0.hasPrefix("state_") && !Patches.imageInputs.contains($0) })
    for node in g.nodes where layoutOps.contains(node.op) {
      if let x = node.inputs.first, pieces.contains(x), node.inputs.dropFirst().allSatisfy({ $0.isEmpty || initializers.contains($0) }) {
        pieces.formUnion(node.outputs.filter { !$0.isEmpty })
      }
    }
    return pieces
  }

  /// Tensors made from the graph's inputs other than the images, and
  /// initializers, alone (and those inputs): what any chunk can make again
  /// for itself, so they do not count as crossing a cut. BM Nav's wrapper
  /// slices and casts its desire and feature queues ahead of the trunk.
  static func sideTensors(_ g: Graph) -> Set<String> {
    let initializers = Set(g.initializers.map(\.key))
    var side = Set(g.inputs.map(\.key).filter { !Patches.imageInputs.contains($0) })
    for node in g.nodes {
      let data = node.inputs.filter { !$0.isEmpty && !initializers.contains($0) }
      if data.allSatisfy(side.contains) {
        side.formUnion(node.outputs.filter { !$0.isEmpty })
      }
    }
    return side
  }

  /// Where `chunks` cuts: (the node after which, the one tensor crossing),
  /// in order.
  static func chunkCuts(_ g: Graph, count: Int) -> [(index: Int, tensor: String)] {
    guard let mask = try? visionMask(g) else { return [] }
    var weightOf: [String: Int] = [:]
    for t in g.initializers { weightOf[t.key] = t.raw?.count ?? 0 }
    var lastUse: [String: Int] = [:]
    for (k, node) in g.nodes.enumerated() {
      for name in node.inputs where !name.isEmpty { lastUse[name] = k }
    }
    // A graph output crosses a cut only if a later node reads it: the chunk
    // that makes it gives it out (`chunks`). BM Nav's wrapper makes
    // next_state_img_q first; counted live to the end, it left no cut.
    let outputs = Set(g.outputs.map(\.key))
    let shaped = Set(
      (g.inputs + g.valueInfo + g.outputs).filter { vi in
        guard let dims = vi.shape?.dims else { return false }
        return dims.allSatisfy { $0.value != nil }
      }.map(\.key))

    // Weights read up to and including each node, each counted at its first reader.
    var counted = Set<String>()
    var weight = 0
    var weightAt: [Int] = []
    for node in g.nodes {
      for name in node.inputs where !counted.contains(name) {
        if let w = weightOf[name] {
          counted.insert(name)
          weight += w
        }
      }
      weightAt.append(weight)
    }
    let total = weight

    var candidates: [(index: Int, tensor: String, weight: Int)] = []
    var live = Set<String>()
    let side = sideTensors(g)
    for (k, node) in g.nodes.enumerated() {
      live.formUnion(node.outputs.filter { !$0.isEmpty && !side.contains($0) })
      live = live.filter { (lastUse[$0] ?? -1) > k }
      if mask[k], live.count == 1, let t = live.first, shaped.contains(t), !outputs.contains(t) {
        candidates.append((k, t, weightAt[k]))
      }
    }
    var chosen: [(index: Int, tensor: String)] = []
    for j in 1..<count {
      let share = total * j / count
      guard let best = candidates.filter({ $0.index > (chosen.last?.index ?? -1) }).min(by: { abs($0.weight - share) < abs($1.weight - share) })
      else { break }
      chosen.append((best.index, best.tensor))
    }
    return chosen
  }

  /// The vision trunk cut into pieces of at most `limit` weight bytes each,
  /// run in order, each cut where exactly one tensor crosses: as few pieces
  /// as fit, each cut the one nearest an even share of the weight. Apple cuts
  /// its Stable Diffusion UNet the same way for the Neural Engine on iOS and
  /// iPadOS, into chunks of under 1 GB of weights (ml-stable-diffusion,
  /// `--chunk-unet`). Swift's alone, not Python's. A trunk within the limit
  /// comes back as it is, and so does one no set of cuts brings within it.
  static func chunks(_ vision: Model, limit: Int64) throws -> [Model] {
    guard let g = vision.graph else { throw OnnxError("the model has no graph") }
    var sizes: [String: Int64] = [:]
    for t in g.initializers where sizes[t.key] == nil {
      sizes[t.key] = Int64(t.raw?.count ?? 0)
    }
    let total = sizes.values.reduce(0, +)
    guard total > limit, limit > 0 else { return [vision] }
    let cuts = cleanCuts(g, sizes)
    let extractor = try Extractor(vision)
    let inputs = g.inputs.map(\.key)
    let outputs = g.outputs.map(\.key)
    var count = Int((total + limit - 1) / limit)
    while count <= min(8, cuts.count + 1) {
      var chosen: [Cut] = []
      for j in 1..<count {
        let target = total * Int64(j) / Int64(count)
        let after = chosen.last?.node ?? -1
        guard let best = cuts.filter({ $0.node > after }).min(by: { abs($0.before - target) < abs($1.before - target) }) else { break }
        chosen.append(best)
      }
      if chosen.count == count - 1 {
        let ends = chosen.map(\.tensor)
        let pieces = try zip([inputs] + ends.map { [$0] }, ends.map { [$0] } + [outputs]).map {
          try extractor.extract(inputs: $0.0, outputs: $0.1)
        }
        let weights = pieces.map { piece in
          piece.graph!.initializers.reduce(Int64(0)) { $0 + Int64($1.raw?.count ?? 0) }
        }
        if weights.allSatisfy({ $0 <= limit }) {
          return pieces
        }
      }
      count += 1
    }
    return [vision]
  }

  struct Cut: Equatable {
    /// The cut falls after this node.
    let node: Int
    /// The one tensor that crosses it.
    let tensor: String
    /// The initializer bytes first read at or before `node`.
    let before: Int64
  }

  /// Every point between two nodes where a single tensor, made inside the
  /// graph and with a recorded shape, is all that later nodes and the
  /// outputs still read: the image inputs read later, two tensors alive, or
  /// an output made early each rule a point out.
  static func cleanCuts(_ g: Graph, _ sizes: [String: Int64]) -> [Cut] {
    let inputs = Set(g.inputs.map(\.key))
    let outputs = Set(g.outputs.map(\.key))
    var lastUse: [String: Int] = [:]
    for (k, node) in g.nodes.enumerated() {
      for name in node.inputs where !name.isEmpty && sizes[name] == nil {
        lastUse[name] = k
      }
    }
    for name in outputs {
      lastUse[name] = g.nodes.count
    }
    let typed = Set((g.inputs + g.valueInfo + g.outputs).filter { $0.shape != nil }.map(\.key))
    var live = inputs.filter { lastUse[$0] != nil }
    var seen = Set<String>()
    var before: Int64 = 0
    var cuts: [Cut] = []
    for (k, node) in g.nodes.enumerated().dropLast() {
      for name in node.inputs where !name.isEmpty {
        if let size = sizes[name], seen.insert(name).inserted {
          before += size
        }
      }
      live.formUnion(node.outputs.filter { !$0.isEmpty && (lastUse[$0] ?? -1) > k })
      live = live.filter { (lastUse[$0] ?? -1) > k }
      if live.count == 1, let name = live.first, !inputs.contains(name), !outputs.contains(name), typed.contains(name) {
        cuts.append(Cut(node: k, tensor: name, before: before))
      }
    }
    return cuts
  }

  /// Per node, in graph order: whether it depends on the image inputs alone
  /// (_vision_mask). Nodes reading only initializers count as neither.
  static func visionMask(_ g: Graph) throws -> [Bool] {
    let initializers = Set(g.initializers.map(\.key))
    let imageInputs = Set(g.inputs.map(\.key).filter(Patches.imageInputs.contains))
    guard !imageInputs.isEmpty else {
      throw OnnxError("model has none of \(Patches.imageInputsRepr) as graph inputs")
    }
    var visionTensors = imageInputs
    return g.nodes.map { node in
      let data = node.inputs.filter { !$0.isEmpty && !initializers.contains($0) }
      let vision = !data.isEmpty && data.allSatisfy(visionTensors.contains)
      if vision {
        visionTensors.formUnion(node.outputs)
      }
      return vision
    }
  }

  /// The latest vision tensor every one of `handed` is computed from and
  /// nothing else of the images (_trunk_end), or nil. The check comes before
  /// each step, as in the Python, so a set that narrows to one tensor only
  /// at the very first node is not found.
  static func trunkEnd(_ g: Graph, _ mask: [Bool], images: [String], handed: [String]) -> String? {
    let initializers = Set(g.initializers.map(\.key))
    let never = Set(g.outputs.map(\.key)).union(images)
    var live = Set(handed)
    for (node, vision) in zip(g.nodes, mask).reversed() {
      if live.count == 1, live.isDisjoint(with: never) {
        return live.first
      }
      if vision, !live.isDisjoint(with: node.outputs) {
        live.subtract(node.outputs)
        live.formUnion(node.inputs.filter { !$0.isEmpty && !initializers.contains($0) })
      }
    }
    return nil
  }
}

/// onnx.utils.Extractor (onnx 1.22), for a model already in memory.
///
/// What each extracted model gets, as extract_model builds it:
/// - nodes: those reachable backwards from the outputs, stopping at the
///   inputs, in the original order;
/// - initializers and value_info: those named by any of those nodes' inputs or
///   outputs, in the order of the name maps below. The value_info map is the
///   graph's value_info updated with its inputs and then its outputs, so it
///   holds the graph inputs and outputs too, and they land in value_info;
/// - inputs and outputs: the map's entries for the names asked for;
/// - the graph named `Extracted from {<name>}`, with no doc_string or
///   metadata_props, and no sparse initializers or quantization annotations
///   (either one in the source is an error);
/// - the model: ir_version and opset_import copied, producer_name
///   "onnx.utils.extract_model", the local functions the nodes call, and
///   nothing else: no producer_version, domain, model_version, doc_string or
///   metadata_props. The COREML_CACHE_KEY is added afterwards.
struct Extractor {
  private let model: Model
  private let graph: Graph
  private let initializerOrder: [String]
  private let initializers: [String: Tensor]
  private let valueInfoOrder: [String]
  private let valueInfos: [String: ValueInfo]
  private let producers: [String: Int]

  init(_ model: Model) throws {
    guard let graph = model.graph else { throw OnnxError("the model has no graph") }
    self.model = model
    self.graph = graph

    // Python dicts: a repeated name keeps its first position and its last value.
    var order: [String] = []
    var tensors: [String: Tensor] = [:]
    for t in graph.initializers {
      if tensors.updateValue(t, forKey: t.key) == nil { order.append(t.key) }
    }
    initializerOrder = order
    initializers = tensors

    var viOrder: [String] = []
    var vis: [String: ValueInfo] = [:]
    for vi in graph.valueInfo + graph.inputs + graph.outputs {
      if vis.updateValue(vi, forKey: vi.key) == nil { viOrder.append(vi.key) }
    }
    valueInfoOrder = viOrder
    valueInfos = vis

    var producers: [String: Int] = [:]
    for (k, node) in graph.nodes.enumerated() {
      for name in node.outputs where !name.isEmpty {
        guard producers[name] == nil else { throw OnnxError("two nodes produce \(name)") }
        producers[name] = k
      }
    }
    self.producers = producers
  }

  func extract(inputs: [String], outputs: [String]) throws -> Model {
    let newInputs = try collectIO(inputs)
    let newOutputs = try collectIO(outputs)
    let nodes = reachableNodes(inputs: inputs, outputs: outputs).map { graph.nodes[$0] }

    var names = Set<String>()
    for node in nodes {
      names.formUnion(node.inputs)
      names.formUnion(node.outputs)
    }
    let tensors = initializerOrder.filter(names.contains).map { initializers[$0]! }
    let valueInfo = valueInfoOrder.filter(names.contains).map { valueInfos[$0]! }
    if graph.sparseInitializers != 0 {
      throw OnnxError("len_sparse_initializer is \(graph.sparseInitializers), it must be 0.")
    }
    if graph.quantizationAnnotations != 0 {
      throw OnnxError("len_quantization_annotation is \(graph.quantizationAnnotations), it must be 0.")
    }

    var g = Graph()
    g.nodes = nodes
    g.name = "Extracted from {\(graph.name ?? "")}"
    g.initializers = tensors
    g.inputs = newInputs
    g.outputs = newOutputs
    g.valueInfo = valueInfo

    var m = Model()
    // make_model sets ir_version, so it is always written, 0 included.
    m.irVersion = model.irVersion ?? 0
    m.producerName = "onnx.utils.extract_model"
    m.graph = g
    m.opsets = model.opsets
    m.functions = referredFunctions(nodes)
    return m
  }

  private func collectIO(_ names: [String]) throws -> [ValueInfo] {
    let missing = names.filter { valueInfos[$0] == nil }
    if !missing.isEmpty {
      throw OnnxError("The following names were not found in value_infos: \(missing.joined(separator: ", "))")
    }
    return names.map { valueInfos[$0]! }
  }

  private func reachableNodes(inputs: [String], outputs: [String]) -> [Int] {
    let stops = Set(inputs)
    var reachable = Set<Int>()
    for name in outputs {
      var stack = [name]
      while let current = stack.popLast() {
        if stops.contains(current) { continue }
        if let k = producers[current], !reachable.contains(k) {
          reachable.insert(k)
          stack.append(contentsOf: graph.nodes[k].inputs.filter { !$0.isEmpty })
        }
      }
    }
    return reachable.sorted()
  }

  /// The model's local functions the nodes call, directly or through another
  /// function, in the order a breadth-first walk finds them.
  private func referredFunctions(_ nodes: [Node]) -> [LocalFunction] {
    struct Key: Hashable {
      let name: String
      let domain: String
    }
    var available: [Key: LocalFunction] = [:]
    for f in model.functions {
      available[Key(name: f.name, domain: f.domain)] = f
    }
    var found: [LocalFunction] = []
    var queue = nodes.map { Key(name: $0.op, domain: $0.domainName) }
    var head = 0
    while head < queue.count {
      let key = queue[head]
      head += 1
      if let f = available.removeValue(forKey: key) {
        found.append(f)
        queue.append(contentsOf: f.calls.map { Key(name: $0.opType, domain: $0.domain) })
      }
    }
    return found
  }
}
