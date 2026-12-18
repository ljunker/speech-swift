import XCTest
@testable import KokoroTTS

final class KokoroTrailingTrimTests: XCTestCase {
    private let rate = 24000

    /// A sine of the given RMS, `seconds` long.
    private func tone(rms: Float, seconds: Double) -> [Float] {
        let amplitude = rms * Float(2).squareRoot()
        return (0..<Int(seconds * Double(rate))).map {
            amplitude * sin(2 * .pi * 220 * Float($0) / Float(rate))
        }
    }

    private func rms(_ samples: ArraySlice<Float>) -> Float {
        sqrt(samples.reduce(0) { $0 + $1 * $1 } / Float(max(1, samples.count)))
    }

    /// A soft ending like the "ße" in "Straße" stays audible.
    func testKeepsSoftGermanEnding() {
        let speech = tone(rms: 0.1, seconds: 0.5)
        let softEnding = tone(rms: 0.01, seconds: 0.15)
        var audio = speech + softEnding + [Float](repeating: 0, count: rate / 5)

        KokoroTTSModel.trimTrailingArtifacts(&audio, sampleRate: rate)

        let endingRange = speech.count..<(speech.count + softEnding.count / 2)
        XCTAssertGreaterThan(rms(audio[endingRange]), 0.005)
    }

    /// Low-level noise after the hangover is silenced.
    func testSilencesTrailingNoise() {
        let speech = tone(rms: 0.1, seconds: 0.5)
        let noise = tone(rms: 0.004, seconds: 0.3)
        var audio = speech + noise

        KokoroTTSModel.trimTrailingArtifacts(&audio, sampleRate: rate)

        // The last window above the floor may overlap the speech only partly.
        let window = rate / 20
        let hangover = Int(KokoroTTSModel.trailingHangoverSeconds * Double(rate))
        let tail = audio[(speech.count + window + hangover)...]
        XCTAssertTrue(tail.allSatisfy { $0 == 0 })
    }

    /// The kept audio fades to zero instead of ending in a hard cut.
    func testFadesOutAtCut() {
        var audio = tone(rms: 0.1, seconds: 0.5) + tone(rms: 0.004, seconds: 0.3)

        KokoroTTSModel.trimTrailingArtifacts(&audio, sampleRate: rate)

        let lastNonZero = audio.lastIndex { $0 != 0 } ?? 0
        XCTAssertLessThan(abs(audio[lastNonZero]), 0.001)
    }
}
