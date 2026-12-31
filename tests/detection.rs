use image::{RgbImage, imageops};
use rustface::{Detector, FaceInfo, ImageData};

/// The left and top edges, width, height, and score.
type Expected = (f32, f32, f32, f32, f32);

// These are the results of OpenCV 4, using the same model.

const SCIENTISTS: &[Expected] = &[
    (54.5, 190.9, 46.0, 57.7, 0.92),
    (108.7, 248.5, 48.4, 62.7, 0.92),
    (214.6, 212.5, 45.8, 57.0, 0.92),
    (245.6, 39.0, 44.9, 55.7, 0.91),
    (288.8, 257.8, 52.1, 68.5, 0.92),
    (377.0, 80.5, 42.8, 54.6, 0.92),
    (385.0, 196.9, 45.1, 60.5, 0.93),
    (469.4, 253.2, 46.9, 57.6, 0.93),
    (469.9, 123.3, 42.9, 53.4, 0.92),
    (569.8, 197.1, 50.4, 63.0, 0.93),
    (617.0, 96.5, 44.6, 58.3, 0.91),
    (666.0, 260.7, 50.9, 65.9, 0.92),
    (768.1, 124.8, 40.5, 50.9, 0.90),
    (774.8, 189.3, 42.5, 54.8, 0.92),
    (870.1, 247.2, 52.9, 67.9, 0.92),
    (901.5, 91.1, 42.4, 55.7, 0.93),
    (925.4, 187.4, 44.8, 59.0, 0.92),
    (1018.3, 103.7, 42.4, 55.1, 0.89),
    (1045.1, 249.9, 50.2, 61.0, 0.92),
    (1090.2, 202.3, 41.5, 54.1, 0.92),
    (1141.4, 93.8, 41.6, 53.5, 0.90),
    (1171.7, 252.2, 45.9, 61.0, 0.92),
    (1267.1, 206.4, 48.1, 63.2, 0.93),
    (1286.4, 96.7, 36.7, 46.3, 0.92),
    (1363.2, 259.3, 45.3, 55.5, 0.93),
    (1376.7, 38.4, 43.6, 54.8, 0.92),
    (1426.7, 210.2, 48.3, 64.6, 0.92),
    (1443.3, 94.6, 41.8, 53.5, 0.89),
    (1494.4, 276.9, 46.9, 58.9, 0.92),
];

const STS107: &[Expected] = &[
    (83.7, 82.3, 38.9, 51.0, 0.93),
    (149.1, 133.6, 41.4, 58.6, 0.93),
    (218.6, 103.2, 36.5, 44.2, 0.93),
    (305.2, 143.6, 35.7, 45.4, 0.92),
    (382.3, 91.2, 38.0, 48.0, 0.93),
    (434.6, 143.1, 40.2, 51.4, 0.92),
    (515.5, 109.6, 39.8, 51.6, 0.93),
];

const APOLLO11: &[Expected] = &[
    (134.2, 174.4, 53.1, 72.9, 0.93),
    (283.7, 84.1, 49.7, 67.6, 0.94),
    (437.9, 183.8, 50.6, 67.5, 0.92),
];

fn load(name: &str) -> RgbImage {
    image::open(format!("assets/test/{name}"))
        .unwrap()
        .to_rgb8()
}

fn detect(detector: &Detector, image: &RgbImage) -> Vec<FaceInfo> {
    detector.detect(&ImageData::from_rgb(image, image.width(), image.height()))
}

#[track_caller]
fn assert_faces(actual: &[FaceInfo], expected: &[Expected]) {
    assert_eq!(actual.len(), expected.len(), "number of faces: {actual:#?}");
    // Faces with almost the same score may trade places, so do not rely on their order.
    for &(x, y, width, height, score) in expected {
        assert!(
            actual.iter().any(|face| {
                let bbox = face.bbox();
                (bbox.x() - x).abs() < 0.2
                    && (bbox.y() - y).abs() < 0.2
                    && (bbox.width() - width).abs() < 0.2
                    && (bbox.height() - height).abs() < 0.2
                    && (face.score() - score).abs() < 0.01
            }),
            "missing face {:?} in {actual:#?}",
            (x, y, width, height, score)
        );
    }
}

#[test]
fn scientists() {
    // Larger images are searched at several scales, unlike by OpenCV.
    let image = imageops::crop_imm(&load("scientists.jpg"), 0, 0, 1666, 480).to_image();
    let faces = detect(&Detector::new(), &image);
    assert_faces(&faces, SCIENTISTS);
    assert!(faces.is_sorted_by(|a, b| a.score() >= b.score()));
}

#[test]
fn faces_at_several_scales_are_returned_once() {
    assert_eq!(detect(&Detector::new(), &load("scientists.jpg")).len(), 29);
}

#[test]
fn large_faces_are_found() {
    let image = imageops::crop_imm(&load("apollo11.png"), 100, 150, 120, 120).to_image();
    for size in [120, 480, 1000, 3000] {
        let image = imageops::resize(&image, size, size, imageops::FilterType::Triangle);
        let faces = detect(&Detector::new(), &image);
        let [face] = faces[..] else {
            panic!("{} faces at size {size}", faces.len());
        };
        let bbox = face.bbox();
        let scale = size as f32 / 120.0;
        for (actual, expected) in [
            (bbox.x(), 34.2),
            (bbox.y(), 24.4),
            (bbox.width(), 53.1),
            (bbox.height(), 72.9),
        ] {
            assert!(
                (actual / scale - expected).abs() < 4.0,
                "{bbox:?} at size {size}"
            );
        }
    }
}

#[test]
fn sts107() {
    assert_faces(&detect(&Detector::new(), &load("sts107.png")), STS107);
}

#[test]
fn apollo11() {
    assert_faces(&detect(&Detector::new(), &load("apollo11.png")), APOLLO11);
}

#[test]
fn landmarks() {
    let faces = detect(&Detector::new(), &load("apollo11.png"));
    let armstrong = faces.iter().find(|face| face.bbox().x() < 200.0).unwrap();
    let landmarks = armstrong.landmarks();
    for (actual, expected) in [
        (landmarks.right_eye, (154.8, 203.2)),
        (landmarks.left_eye, (179.7, 202.6)),
        (landmarks.nose, (171.9, 217.5)),
        (landmarks.right_mouth_corner, (156.0, 228.3)),
        (landmarks.left_mouth_corner, (177.1, 228.1)),
    ] {
        let distance = f32::hypot(actual.0 - expected.0, actual.1 - expected.1);
        assert!(distance < 0.2, "{actual:?} instead of {expected:?}");
    }
}

#[test]
fn faces_can_be_partially_outside_of_the_image() {
    let image = imageops::crop_imm(&load("apollo11.png"), 290, 95, 250, 200).to_image();
    assert_faces(
        &detect(&Detector::new(), &image),
        &[
            (1.9, -2.8, 42.8, 58.2, 0.93),
            (147.9, 87.6, 51.4, 67.7, 0.92),
        ],
    );
}

#[test]
fn colors_are_in_the_right_order() {
    // The test images do not have any colors. OpenCV does not search larger images at half the size.
    let mut image = imageops::crop_imm(&load("apollo11.png"), 0, 0, 640, 480).to_image();
    for pixel in image.pixels_mut() {
        let [value, ..] = pixel.0;
        pixel.0 = [value, value / 2, value / 4];
    }
    assert_faces(
        &detect(&Detector::new(), &image),
        &[
            (134.0, 174.9, 53.1, 71.9, 0.94),
            (284.4, 82.0, 50.2, 69.7, 0.94),
            (438.1, 181.2, 51.5, 69.6, 0.93),
        ],
    );
}

#[test]
fn gray_and_rgb_images_with_the_same_colors_give_the_same_result() {
    let gray = image::open("assets/test/apollo11.png").unwrap().to_luma8();
    let rgb = image::DynamicImage::from(gray.clone()).to_rgb8();
    let detector = Detector::new();
    let faces = detector.detect(&ImageData::from_gray(&gray, gray.width(), gray.height()));
    assert_eq!(faces.len(), 3);
    assert_eq!(faces, detect(&detector, &rgb));
}

#[test]
fn a_detector_can_be_reused_for_images_of_different_sizes() {
    let detector = Detector::new();
    let (sts107, apollo11) = (load("sts107.png"), load("apollo11.png"));
    assert_faces(&detect(&detector, &sts107), STS107);
    assert_faces(&detect(&detector, &apollo11), APOLLO11);
    assert_faces(&detect(&detector, &sts107), STS107);
}

#[test]
fn the_number_of_threads_does_not_change_the_result() {
    let mut detector = Detector::new();
    detector.set_score_threshold(0.1);
    let scientists = load("scientists.jpg");
    for (width, height) in [(1666, 577), (500, 33), (41, 300), (333, 222)] {
        let image = imageops::crop_imm(&scientists, 0, 0, width, height).to_image();
        detector.set_max_threads(1);
        let expected = detect(&detector, &image);
        for threads in [2, 3, 8, 50] {
            detector.set_max_threads(threads);
            assert_eq!(detect(&detector, &image), expected, "{threads} threads");
        }
    }
}

#[test]
fn small_and_blank_images_do_not_contain_faces() {
    let mut detector = Detector::new();
    for min_face_size in [0, 50, 1000] {
        detector.set_min_face_size(min_face_size);
        for (width, height) in [(1, 1), (1, 100), (33, 2), (32, 32), (200, 150)] {
            for color in [0, 127, 255] {
                let image = RgbImage::from_pixel(width, height, image::Rgb([color; 3]));
                assert_eq!(detect(&detector, &image), []);
            }
        }
    }
}

#[test]
fn score_threshold_is_respected() {
    let mut detector = Detector::new();
    let image = load("scientists.jpg");
    detector.set_score_threshold(0.9);
    let faces = detect(&detector, &image);
    assert!((20..29).contains(&faces.len()), "{}", faces.len());
    assert!(faces.iter().all(|face| face.score() >= 0.9));

    detector.set_score_threshold(1.0);
    assert_eq!(detect(&detector, &image), []);
}

#[test]
fn min_face_size_is_respected() {
    let image = load("apollo11.png");
    let (width, height) = (4 * image.width(), 4 * image.height());
    let image = imageops::resize(&image, width, height, imageops::FilterType::Triangle);
    let mut detector = Detector::new();
    let all_faces = detect(&detector, &image);

    // The heights are 292, 270 and 270 pixels.
    for (min_size, count) in [(20, 3), (100, 3), (240, 3), (350, 0), (100_000, 0)] {
        detector.set_min_face_size(min_size);
        let faces = detect(&detector, &image);
        assert_eq!(faces.len(), count, "faces of at least {min_size} pixels");
        for face in faces {
            assert!(face.bbox().height() >= min_size as f32);
            let nose = face.landmarks().nose;
            assert!(
                all_faces.iter().any(|other| {
                    let other = other.landmarks().nose;
                    (nose.0 - other.0).hypot(nose.1 - other.1) < 25.0
                }),
                "nose at {nose:?} with a minimum of {min_size}, expected {all_faces:#?}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "Illegal threshold")]
fn score_threshold_has_to_be_a_number() {
    Detector::new().set_score_threshold(f32::NAN);
}

#[test]
#[should_panic(expected = "At least one thread")]
fn there_has_to_be_a_thread() {
    Detector::new().set_max_threads(0);
}

#[test]
#[should_panic(expected = "Illegal size")]
fn images_can_not_be_empty() {
    ImageData::from_gray(&[], 0, 10);
}

#[test]
fn detector_can_be_shared_between_threads() {
    let detector = Detector::new();
    let image = load("apollo11.png");
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| assert_faces(&detect(&detector, &image), APOLLO11));
        }
    });
}
