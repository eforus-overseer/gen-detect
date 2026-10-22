use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, BinaryArray, Int64Array, ListArray, StringArray, StructArray};
use arrow_schema::{DataType, Field};
use image::{GrayImage, ImageFormat, Luma};
use jev_gen_detect::config::Mode;
use jev_gen_detect::datasets::{
    bbox_from_mask, bbox_from_xyxy, cell_bytes, cell_string, DatasetsFile, Fields, Labeler,
};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn fields(kv: &[(&str, &str)]) -> Fields {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn shipped() -> DatasetsFile {
    DatasetsFile::load(Path::new("config/datasets.toml")).unwrap()
}

#[test]
fn tiny_genimage_labels() {
    let ds = shipped();
    let l = Labeler::new(ds.get("tiny-genimage").unwrap()).unwrap();
    assert_eq!(
        l.label(Mode::Binary, &fields(&[("generator", "Real")]))
            .as_deref(),
        Some("authentic")
    );
    assert_eq!(
        l.label(Mode::Binary, &fields(&[("generator", "SD15")]))
            .as_deref(),
        Some("generated")
    );
    assert_eq!(
        l.label(Mode::Generator, &fields(&[("generator", "Wukong")]))
            .as_deref(),
        Some("stable_diffusion")
    );
    assert_eq!(
        l.label(Mode::Generator, &fields(&[("generator", "BigGAN")]))
            .as_deref(),
        Some("gan")
    );
    assert_eq!(
        l.label(Mode::Generator, &fields(&[("generator", "GLIDE")]))
            .as_deref(),
        Some("other_diffusion")
    );
}

#[test]
fn community_forensics_labels_and_nsfw_exclusion() {
    let ds = shipped();
    let l = Labeler::new(ds.get("community-forensics").unwrap()).unwrap();
    let real = fields(&[
        ("label", "0"),
        ("model_name", "DFGAN"),
        ("architecture", "GAN"),
        ("nsfw_flag", "False"),
    ]);
    assert_eq!(l.label(Mode::Generator, &real).as_deref(), Some("real"));
    assert!(!l.excluded(&real));
    let dalle = fields(&[
        ("label", "1"),
        ("model_name", "DALLE3"),
        ("architecture", "Diffusion"),
    ]);
    assert_eq!(l.label(Mode::Generator, &dalle).as_deref(), Some("openai"));
    let gan = fields(&[
        ("label", "1"),
        ("model_name", "DFGAN"),
        ("architecture", "GAN"),
    ]);
    assert_eq!(l.label(Mode::Generator, &gan).as_deref(), Some("gan"));
    assert!(l.excluded(&fields(&[("nsfw_flag", "True")])));
}

#[test]
fn box_only_dataset_has_no_mode2() {
    let ds = shipped();
    let l = Labeler::new(ds.get("coco-inpainted").unwrap()).unwrap();
    assert_eq!(
        l.label(Mode::Binary, &Fields::new()).as_deref(),
        Some("generated")
    );
    assert_eq!(l.label(Mode::Generator, &Fields::new()), None);
}

#[test]
fn unknown_dataset_error_lists_keys() {
    let err = shipped().get("nope").unwrap_err().to_string();
    assert!(err.contains("tiny-genimage"), "{err}");
}

#[test]
fn cell_string_maps_class_labels_and_renders_lists() {
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![4]));
    let names: Vec<String> = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cell_string(&ints, 0, &names).as_deref(), Some("Midjourney"));
    let strs: ArrayRef = Arc::new(StringArray::from(vec![Some("DFGAN"), None]));
    assert_eq!(cell_string(&strs, 0, &[]).as_deref(), Some("DFGAN"));
    assert_eq!(cell_string(&strs, 1, &[]), None);
    let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
        Some(vec![Some(830), Some(162), Some(918), Some(237)]),
    ]));
    assert_eq!(
        cell_string(&list, 0, &[]).as_deref(),
        Some("[830, 162, 918, 237]")
    );
}

#[test]
fn cell_bytes_reads_binary_and_hf_image_struct() {
    let bin: ArrayRef = Arc::new(BinaryArray::from(vec![Some(b"abc".as_ref())]));
    assert_eq!(cell_bytes(&bin, 0), Some(b"abc".to_vec()));
    let s: ArrayRef = Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("bytes", DataType::Binary, true)),
            Arc::new(BinaryArray::from(vec![Some(b"xyz".as_ref())])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("path", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec![Some("a.png")])) as ArrayRef,
        ),
    ]));
    assert_eq!(cell_bytes(&s, 0), Some(b"xyz".to_vec()));
}

#[test]
fn bbox_truth_from_xyxy_and_mask() {
    let r = bbox_from_xyxy("[830, 162, 918, 237]", "[1024, 705]").unwrap();
    assert!((r.left - 830.0 / 1024.0).abs() < 1e-12 && (r.bottom - 237.0 / 705.0).abs() < 1e-12);
    assert!(bbox_from_xyxy("[1, 2]", "[10, 10]").is_none());

    let mut mask = GrayImage::new(100, 50);
    for y in 5..25 {
        for x in 10..30 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }
    let mut png = Vec::new();
    mask.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .unwrap();
    let r = bbox_from_mask(&png).unwrap();
    assert_eq!((r.left, r.right, r.top, r.bottom), (0.1, 0.3, 0.1, 0.5));
    let mut empty = Vec::new();
    GrayImage::new(10, 10)
        .write_to(&mut Cursor::new(&mut empty), ImageFormat::Png)
        .unwrap();
    assert!(bbox_from_mask(&empty).is_none());
}
