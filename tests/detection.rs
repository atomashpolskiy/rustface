//! End-to-end regression tests.
//!
//! The expected faces were recorded with rustface 0.1.7, whose detections were in turn verified to be
//! identical to those of the original C++ SeetaFace engine.

use rustface::{Detector, FaceInfo, ImageData};

const MODEL: &str = "model/seeta_fd_frontal_v1.0.bin";

/// Scores are sums of floats, so leave some room for differences between platforms.
const SCORE_TOLERANCE: f64 = 0.02;

/// x, y, size (boxes are square), score
type Expected = (i32, i32, u32, f64);

const STS107: &[Expected] = &[
    (434, 144, 42, 15.906),
    (513, 112, 43, 16.567),
    (302, 146, 43, 14.879),
    (148, 137, 46, 20.975),
    (379, 92, 44, 13.767),
    (77, 82, 47, 15.868),
    (220, 107, 33, 10.943),
];

const APOLLO11: &[Expected] = &[
    (280, 89, 59, 20.351),
    (135, 180, 57, 17.963),
    (432, 186, 59, 20.998),
];

const SCIENTISTS: &[Expected] = &[
    (1135, 95, 53, 10.867),
    (613, 97, 52, 9.000),
    (1258, 207, 62, 23.820),
    (1490, 276, 54, 16.963),
    (566, 198, 58, 17.989),
    (379, 194, 58, 17.994),
    (1359, 260, 53, 12.631),
    (766, 190, 57, 13.717),
    (283, 258, 62, 11.820),
    (107, 253, 55, 25.375),
    (1418, 210, 62, 15.995),
    (1283, 98, 44, 11.826),
    (1084, 203, 54, 13.768),
    (1367, 36, 59, 8.996),
    (865, 249, 63, 14.875),
    (902, 96, 45, 19.436),
    (376, 84, 47, 12.618),
    (209, 209, 57, 16.987),
    (466, 127, 50, 4.999),
    (921, 188, 52, 10.946),
    (47, 192, 57, 13.564),
    (660, 260, 63, 22.697),
    (1165, 251, 59, 16.471),
    (1042, 249, 63, 13.425),
    (463, 259, 55, 10.545),
    (1434, 93, 59, 7.770),
    (760, 122, 53, 3.986),
    (240, 36, 58, 7.447),
    (1015, 107, 51, 8.880),
];

fn detector() -> Box<dyn Detector> {
    let mut detector = rustface::create_detector(MODEL).unwrap();
    detector.set_score_thresh(2.0);
    detector
}

fn load(name: &str) -> image::GrayImage {
    image::open(format!("assets/test/{name}"))
        .unwrap()
        .to_luma8()
}

fn detect(detector: &dyn Detector, image: &image::GrayImage) -> Vec<FaceInfo> {
    detector.detect(&ImageData::new(image, image.width(), image.height()))
}

#[track_caller]
fn assert_faces(actual: &[FaceInfo], expected: &[Expected]) {
    assert_eq!(actual.len(), expected.len(), "number of faces: {actual:#?}");
    // Faces with almost the same score may trade places, so do not rely on their order.
    for &(x, y, size, score) in expected {
        assert!(
            actual.iter().any(|face| {
                let bbox = face.bbox();
                (bbox.x(), bbox.y(), bbox.width(), bbox.height()) == (x, y, size, size)
                    && (face.score() - score).abs() < SCORE_TOLERANCE
            }),
            "missing face {:?} in {actual:#?}",
            (x, y, size, score)
        );
    }
}

#[test]
fn scientists() {
    assert_faces(&detect(&*detector(), &load("scientists.jpg")), SCIENTISTS);
}

#[test]
fn sts107() {
    assert_faces(&detect(&*detector(), &load("sts107.png")), STS107);
}

#[test]
fn apollo11() {
    assert_faces(&detect(&*detector(), &load("apollo11.png")), APOLLO11);
}

/// The expected values are from the original C++ engine, as rustface 0.1.7 did not find the face at the edge.
#[test]
fn faces_can_be_partially_outside_of_the_image() {
    let image = image::imageops::crop_imm(&load("apollo11.png"), 290, 95, 250, 200).to_image();
    assert_faces(
        &detect(&*detector(), &image),
        &[(145, 88, 65, 21.966), (-7, -7, 59, 2.996)],
    );
}

#[test]
fn a_detector_can_be_reused_for_images_of_different_sizes() {
    let detector = detector();
    let (sts107, apollo11) = (load("sts107.png"), load("apollo11.png"));
    assert_faces(&detect(&*detector, &sts107), STS107);
    assert_faces(&detect(&*detector, &apollo11), APOLLO11);
    assert_faces(&detect(&*detector, &sts107), STS107);
}

#[test]
fn nothing_is_detected_in_a_blank_image() {
    let image = image::GrayImage::from_pixel(200, 150, image::Luma([127]));
    assert!(detect(&*detector(), &image).is_empty());
}

#[test]
fn small_images_do_not_contain_faces() {
    let detector = detector();
    for (width, height) in [(1, 1), (1, 100), (39, 200), (200, 39), (40, 40), (41, 43)] {
        let image =
            image::GrayImage::from_fn(width, height, |x, y| image::Luma([(x * 31 + y * 17) as u8]));
        assert!(detect(&*detector, &image).is_empty());
    }
}

#[test]
fn min_face_size_is_respected() {
    let mut detector = detector();
    let (sts107, apollo11) = (load("sts107.png"), load("apollo11.png"));

    // This is not smaller than the default.
    detector.set_min_face_size(40);
    assert_faces(&detect(&*detector, &sts107), STS107);

    // The expected values are from the original C++ engine.
    detector.set_min_face_size(50);
    assert_faces(
        &detect(&*detector, &apollo11),
        &[
            (280, 89, 59, 15.549),
            (135, 180, 57, 12.973),
            (437, 188, 57, 14.998),
        ],
    );

    detector.set_min_face_size(100);
    assert!(detect(&*detector, &sts107).is_empty());
}

#[test]
fn max_face_size_is_respected() {
    let mut detector = detector();
    let image = load("apollo11.png");
    detector.set_max_face_size(20);
    assert!(detect(&*detector, &image).is_empty());

    // No limit.
    detector.set_max_face_size(0);
    assert_faces(&detect(&*detector, &image), APOLLO11);
}

#[test]
fn detector_can_be_shared_between_threads() {
    let detector = rustface::create_detector(MODEL).unwrap();
    let pixels = vec![0; 100 * 80];
    let image = ImageData::new(&pixels, 100, 80);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| assert_eq!(detector.detect(&image), []));
        }
    });
}
