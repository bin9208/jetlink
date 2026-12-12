import Foundation
import JetlinkServer
import Testing

@testable import JetlinkORT

/// A driving model with a forecast merged onto it, compiled for the NPU in
/// one piece (up to carrot.83), is compiled again; nothing else is.
@Test func mergedModelCompiledInOnePieceIsStale() {
  func meta(_ inputs: [String]) -> [String: Any] {
    let spec = ModelSpec(
      sha256: "0", nbytes: 1, frameSkip: 4, inputShapes: inputs.map { NamedShape($0, [1, 2]) }, outputShapes: [], outputSlices: [],
      checkpoint: nil)
    return ["spec": spec.dictionary()]
  }
  let merged = meta(["new_img", "state_feat_q", "state_intent_nav_q"])
  #expect(OrtArtifact.staleMerge(layout: .hexagonWhole, sessions: 1, meta: merged) != nil)
  #expect(OrtArtifact.staleMerge(layout: .hexagonWhole, sessions: 2, meta: merged) == nil)
  #expect(OrtArtifact.staleMerge(layout: .plain, sessions: 1, meta: merged) == nil)
  #expect(OrtArtifact.staleMerge(layout: .hexagonWhole, sessions: 1, meta: meta(["new_img", "state_feat_q"])) == nil)
  #expect(OrtArtifact.staleMerge(layout: .hexagonWhole, sessions: 1, meta: [:]) == nil)
}
