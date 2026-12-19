import Foundation
import JetlinkKit

/// The loaded engine, run the way the car will run it, for deciding at home
/// whether a model is fast enough and stays fast enough.
///
/// Frames come at 20 a second with the accelerator idle between them, as
/// scripts/bench_link.py paces them, because a paced stream and not a
/// back-to-back one is what the comma asks for (docs/backends.md). Each frame
/// is the server's whole share of it: the queues, the model, and reading the
/// output back, with the hidden state fed back as modeld does. The link is
/// not in it; run bench_link.py on the comma for that. The run is reported
/// in windows, so a phone that slows as it heats shows it.

/// A benchmark in flight: `cancel()` stops it at the next frame.
public final class BenchmarkRun: @unchecked Sendable {
  private let lock = NSLock()
  private var stop = false

  public init() {}

  public func cancel() {
    lock.lock()
    stop = true
    lock.unlock()
  }

  public var cancelled: Bool {
    lock.lock()
    defer { lock.unlock() }
    return stop
  }
}

extension BenchmarkStats {
  /// Percentiles by nearest rank over the sorted values, as the Python
  /// benchmark prints them.
  package static func of(_ ms: [Double]) -> BenchmarkStats {
    guard !ms.isEmpty else { return .empty }
    let sorted = ms.sorted()
    func percentile(_ q: Double) -> Double { sorted[Int((q * Double(sorted.count - 1)).rounded())] }
    return BenchmarkStats(
      mean: round2(ms.reduce(0, +) / Double(ms.count)), p50: round2(percentile(0.5)), p90: round2(percentile(0.9)), p99: round2(percentile(0.99)),
      max: round2(sorted.last!))
  }
}

/// The device's thermal state as the benchmark reports it: "nominal",
/// "fair", "serious" or "critical", from ProcessInfo on Apple platforms. The
/// Android app passes `ServerHooks.thermal` from PowerManager instead.
public func platformThermal() -> String {
  #if canImport(Darwin)
    thermalLabel(ProcessInfo.processInfo.thermalState)
  #else
    "unknown"
  #endif
}

#if canImport(Darwin)
  func thermalLabel(_ state: ProcessInfo.ThermalState) -> String {
    switch state {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
  }
#endif

extension EngineHost {
  /// Windows the run is reported in, seconds.
  public static let benchmarkWindow = 10
  /// Frames dropped at the start: CoreML settles over the first few.
  public static let benchmarkWarmup = 5
  /// The warm-up ends after this long however few frames it saw, so an
  /// engine that takes seconds a frame is measured rather than dropped.
  public static let benchmarkWarmupSeconds = 1.0
  /// The longest the screen goes without a progress event, for an engine
  /// too slow to finish a second's worth of frames in one.
  static let benchmarkProgressInterval = 1.0

  /// How this build was compiled and what ran beside it, for comparing reports.
  static func buildLine(_ engine: any Engine) -> String {
    #if DEBUG
      let config = "Debug build (unoptimized)"
    #else
      let config = "Release build"
    #endif
    let qos: String
    switch Thread.current.qualityOfService {
    case .userInteractive: qos = "user-interactive"
    case .userInitiated: qos = "user-initiated"
    case .utility: qos = "utility"
    case .background: qos = "background"
    default: qos = "default"
    }
    let notes = engine.notes
    return "\(config), frame thread \(qos)" + (notes.isEmpty ? "" : ", \(notes)")
  }

  /// Runs the loaded engine at 20 Hz for `seconds`, through the real queues
  /// on random camera bytes and zeroed scalars, and emits `.benchmark`
  /// events as it goes: running progress, then done, cancelled or failed.
  /// Refuses while a comma is connected; a comma that connects meanwhile is
  /// told the engine is not ready until the run ends, rather than have its
  /// frames mixed into the benchmark's history. Blocks; call it off the
  /// main thread. The report is the caller's to show; `logsReport` is
  /// ignored.
  public func benchmark(seconds: Double, run: BenchmarkRun, logsReport: Bool = false) throws -> BenchmarkReport {
    do {
      let report = try withEngineHeld(to: "benchmark") { l in
        // The benchmark's own GPU times, before a comma's frames join the block.
        defer { lock.withLock { if loaded === l { l.engine.flushTiming() } } }
        let cpuAtStart = processCPUSeconds()
        let report = try measure(l, seconds: seconds, run: run)
        let cpuAlone = (processCPUSeconds() - cpuAtStart) / max(report.seconds, 0.001)
        // The main Android app stops at the plain run.
        if !report.cancelled && hooks.benchmarkChecks {
          // The auxiliary camera models beside the driving model, while the
          // device is as warm as the run just left it.
          // Half the plain run, at most 30 s: a minute's benchmark gives them 30 s.
          do {
            for line in try auxBenchmark(l, seconds: min(30, seconds / 2), alone: report, cpuAlone: cpuAlone, run: run) {
              log.info("benchmark: \(line)")
            }
          } catch {
            log.error("benchmark: aux: failed: \(error)")
          }
        }
        if !report.cancelled && !run.cancelled && hooks.benchmarkChecks {
          let started = ProcessInfo.processInfo.systemUptime
          let checked = compareWithReference(l) { [weak self] detail in
            self?.emit(
              .benchmark(
                BenchmarkEvent(
                  state: "running", elapsed: round2(report.seconds + ProcessInfo.processInfo.systemUptime - started), total: seconds,
                  frames: report.frames, frame: report.frame, report: nil, detail: detail)))
          }
          for line in checked { log.info("benchmark: \(line)") }
        }
        return report
      }
      emit(
        .benchmark(
          BenchmarkEvent(
            state: report.cancelled ? "cancelled" : "done", elapsed: report.seconds, total: seconds, frames: report.frames, frame: report.frame,
            report: report, detail: "")))
      return report
    } catch {
      emit(.benchmark(BenchmarkEvent(state: "failed", elapsed: 0, total: seconds, frames: 0, frame: nil, report: nil, detail: "\(error)")))
      throw error
    }
  }

  /// Takes the loaded engine for `body`, a benchmark or a probe: refused
  /// while a comma is connected or another holds it, and the history is
  /// reset when it is given back.
  func withEngineHeld<T>(to purpose: String, _ body: (Loaded) throws -> T) throws -> T {
    let l = try lock.withLock {
      guard let l = loaded else { throw HostError.invalid("no model is loaded; prepare one first") }
      if session != nil { throw HostError.invalid("a comma is connected; disconnect it to \(purpose)") }
      if benchmarking { throw HostError.invalid("a benchmark is already running") }
      benchmarking = true
      return l
    }
    defer {
      lock.withLock {
        benchmarking = false
        loaded?.staging.reset()
      }
    }
    return try body(l)
  }

  /// One frame's times, and whether its output was all finite.
  struct FrameRun {
    let queueUs: UInt32
    let acceleratorUs: UInt32
    let outputUs: UInt32
    let totalUs: UInt32
    let finite: Bool
    /// The engine's own parts of the run (`Engine.phases`).
    let phases: [(name: String, us: UInt32)]
  }

  /// One frame on a held engine, as a frame from the comma runs: staged
  /// through the queues, run, read back into `output` as float32, and its
  /// hidden state kept for the next when it is finite.
  func runFrame(_ l: Loaded, warped: [UInt8], packed: [Float], into output: inout [Float]) throws -> FrameRun {
    guard let io = l.engine.outputs[ModelConstants.drivingOutput], io.type == .float || io.type == .float16 else {
      throw HostError.failed("the engine's driving output is not float")
    }
    let count = l.spec.outputCount
    return try lock.withLock {
      guard loaded === l else { throw HostError.failed("the engine was unloaded during the run") }
      let started = DispatchTime.now().uptimeNanoseconds
      try warped.withUnsafeBytes { w in
        try packed.withUnsafeBytes { p in try l.staging.stage(warped: w.baseAddress!, packed: p.baseAddress!) }
      }
      let queueUs = microseconds(since: started)
      try l.engine.run()
      let readStarted = DispatchTime.now().uptimeNanoseconds
      let out = l.staging.layout.output!
      output.withUnsafeMutableBytes { o in
        if io.type == .float16 {
          Convert.f16ToF32(out, o.baseAddress!, count: count)
        } else {
          o.baseAddress!.copyMemory(from: out, byteCount: count * 4)
        }
      }
      let finite = output.withUnsafeBytes { Convert.allFinite($0.baseAddress!, count: count) }
      let outputUs = microseconds(since: readStarted)
      let totalUs = microseconds(since: started)
      let phases = l.engine.phases
      if finite {
        // the hidden state back into the queues, as a frame from the comma does
        l.staging.keep(outputs: out, type: io.type)
      }
      return FrameRun(queueUs: queueUs, acceleratorUs: l.engine.lastGpuUs, outputUs: outputUs, totalUs: totalUs, finite: finite, phases: phases)
    }
  }

  /// `phase` names a run besides the plain one in its log lines and
  /// progress; `afterFrame` hears each frame's total once its reply would be
  /// out, which is when the comma sends an auxiliary job.
  func measure(
    _ l: Loaded, seconds: Double, run: BenchmarkRun, phase: String = "", afterFrame: ((UInt32) -> Void)? = nil
  ) throws -> BenchmarkReport {
    let spec = l.spec
    let device = backend.describe()["device"] ?? ""
    let tag = phase.isEmpty ? "benchmark: " : "benchmark: \(phase): "
    log.info("\(tag)\(device), \(Int(seconds)) s at \(ModelConstants.runFrequency) Hz")

    var generator = SystemRandomNumberGenerator()
    let warped = (0..<spec.warpedBytes).map { _ in UInt8.random(in: 0...255, using: &generator) }
    let packed = spec.restingPacked
    var output = [Float](repeating: 0, count: spec.outputCount)

    var frameMs: [Double] = [], accelMs: [Double] = [], queueMs: [Double] = [], outMs: [Double] = []
    // the engine's own parts of a run (Engine.phases), in the order it gave them
    var phaseMs: [String: [Double]] = [:], phaseOrder: [String] = []
    var nonFinite = 0
    var steadiness = OutputSteadiness(spec: spec)
    var windows: [BenchmarkWindow] = []
    var windowFrames: [Double] = []
    let thermalAtStart = hooks.thermal()
    let period = 1.0 / Double(ModelConstants.runFrequency)
    let warmup = EngineHost.benchmarkWarmup
    let build = EngineHost.buildLine(l.engine)
    let t0 = ProcessInfo.processInfo.systemUptime
    var next = t0
    var windowStart = 0
    var i = 0
    var progressAt = t0
    lock.lock()
    l.staging.reset()
    lock.unlock()
    func progress(_ last: BenchmarkWindow?) {
      progressAt = ProcessInfo.processInfo.systemUptime
      emit(
        .benchmark(
          BenchmarkEvent(
            state: "running", elapsed: round2(ProcessInfo.processInfo.systemUptime - t0), total: seconds, frames: frameMs.count,
            frame: BenchmarkStats.of(frameMs), report: nil,
            detail: (phase.isEmpty ? "" : "\(phase): ") + (last.map { "window \($0.startSecond) s: \($0.thermal)" } ?? ""))))
    }
    while !run.cancelled {
      let elapsed = ProcessInfo.processInfo.systemUptime - t0
      if elapsed >= seconds + Double(warmup) * period { break }
      let wait = next - ProcessInfo.processInfo.systemUptime
      if wait > 0 { Thread.sleep(forTimeInterval: wait) }
      next += period

      let frameAt = ProcessInfo.processInfo.systemUptime - t0
      let frame = try runFrame(l, warped: warped, packed: packed, into: &output)
      afterFrame?(frame.totalUs)

      i += 1
      if i <= warmup && frameAt < EngineHost.benchmarkWarmupSeconds { continue }
      if frame.finite { steadiness?.record(output) } else { nonFinite += 1 }
      frameMs.append(Double(frame.totalUs) / 1000)
      accelMs.append(Double(frame.acceleratorUs) / 1000)
      queueMs.append(Double(frame.queueUs) / 1000)
      outMs.append(Double(frame.outputUs) / 1000)
      windowFrames.append(Double(frame.totalUs) / 1000)
      for part in frame.phases {
        if phaseMs[part.name] == nil { phaseOrder.append(part.name) }
        phaseMs[part.name, default: []].append(Double(part.us) / 1000)
      }
      let second = Int(ProcessInfo.processInfo.systemUptime - t0)
      if second - windowStart >= EngineHost.benchmarkWindow {
        let window = BenchmarkWindow(
          startSecond: windowStart, frame: BenchmarkStats.of(windowFrames), thermal: hooks.thermal())
        windows.append(window)
        windowFrames.removeAll(keepingCapacity: true)
        windowStart = second
        progress(window)
      } else if frameMs.count % ModelConstants.runFrequency == 0
        || ProcessInfo.processInfo.systemUptime - progressAt >= EngineHost.benchmarkProgressInterval
      {
        progress(windows.last)
      }
    }
    if !windowFrames.isEmpty {
      windows.append(
        BenchmarkWindow(startSecond: windowStart, frame: BenchmarkStats.of(windowFrames), thermal: hooks.thermal()))
    }
    if let line = steadiness?.summary { log.info("\(tag)\(line)") }
    // The numbers the report shows on the screen, in the log too, where a
    // shared log bundle carries them: whole frame, the engine's run and its
    // parts, the queues, reading the output back.
    func stats(_ name: String, _ ms: [Double]) -> String {
      let s = BenchmarkStats.of(ms)
      return "\(name) mean \(s.mean) p50 \(s.p50) p90 \(s.p90) max \(s.max)"
    }
    var times = [stats("frame", frameMs), stats("engine", accelMs)]
    times += phaseOrder.map { stats("  \($0)", phaseMs[$0]!) }
    times += [stats("queues", queueMs), stats("output", outMs)]
    log.info("\(tag)\(frameMs.count) frames (\(nonFinite) not finite), ms: \(times.joined(separator: "; "))")
    return BenchmarkReport(
      sha256: l.sha256, device: device, seconds: round2(ProcessInfo.processInfo.systemUptime - t0), frames: frameMs.count,
      frame: BenchmarkStats.of(frameMs), accelerator: BenchmarkStats.of(accelMs), queues: BenchmarkStats.of(queueMs), output: BenchmarkStats.of(outMs),
      build: build, over35: frameMs.filter { $0 > 35 }.count, over50: frameMs.filter { $0 > 50 }.count, windows: windows,
      thermalAtStart: thermalAtStart, thermalAtEnd: hooks.thermal(), cancelled: run.cancelled)
  }
}

/// How much a single-hypothesis plan (carrot's N16: 33 steps of 15, means
/// then stds) and the first lead move from one benchmark frame to the next.
/// The benchmark's camera bytes and scalars never change, so a model that
/// computes right settles to small changes. A graph the accelerator computes
/// wrong keeps moving them by metres, as N16 did on a Snapdragon 8 Elite's
/// NPU in the car.
struct OutputSteadiness {
  private let planEndX: Int
  private let leadX: Int?
  private var last: (y: Float, x: Float, lead: Float?)?
  private var dy: [Float] = [], dx: [Float] = [], dLead: [Float] = []

  /// Nil for a model whose plan is not the 990 floats this reads.
  init?(spec: ModelSpec) {
    guard let plan = spec.outputSlices.first(where: { $0.name == "plan" }), let start = plan.start, let stop = plan.stop,
      stop - start == 2 * 33 * 15
    else { return nil }
    planEndX = start + 32 * 15
    leadX = spec.outputSlices.first(where: { $0.name == "lead" })?.start
  }

  mutating func record(_ output: [Float]) {
    let now = (y: output[planEndX + 1], x: output[planEndX], lead: leadX.map { output[$0] })
    if let last {
      dy.append(abs(now.y - last.y))
      dx.append(abs(now.x - last.x))
      if let a = now.lead, let b = last.lead { dLead.append(abs(a - b)) }
    }
    last = now
  }

  var summary: String? {
    guard !dy.isEmpty else { return nil }
    func text(_ v: [Float]) -> String {
      String(format: "mean %.3f max %.3f", Double(v.reduce(0, +)) / Double(v.count), Double(v.max() ?? 0))
    }
    var line = "output steadiness over \(dy.count + 1) frames, change per frame: plan end y \(text(dy)) m, plan end x \(text(dx)) m"
    if !dLead.isEmpty { line += ", lead x \(text(dLead)) m" }
    return line
  }
}
