use arrow_array::{ArrayRef, BinaryArray, Int64Array, RecordBatch};
use image::{ImageFormat, Rgb, RgbImage};
use jev_gen_detect::datasets::DatasetsFile;
use jev_gen_detect::fetch::{load_manifest, write_manifest, FetchParams, Sampler};
use parquet::arrow::ArrowWriter;
use std::io::Cursor;
use std::sync::Arc;

fn png() -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_pixel(300, 300, Rgb([1, 2, 3]))
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .unwrap();
    out
}

const SPEC: &str = r#"
[datasets.toy]
repo = "x/y"
file_prefix = "data/"
image_column = "image"
strata = ["generator"]
fields.generator = { column = "generator", names = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney"] }
mode1 = [{ field = "generator", pattern = "^Real$", class = "authentic" }, { class = "generated" }]
mode2 = [{ field = "generator", pattern = "^Real$", class = "real" }, { field = "generator", pattern = "^Midjourney$", class = "midjourney" }]
"#;

#[test]
fn sampler_balances_strata_and_writes_images() {
    let tmp = tempfile::tempdir().unwrap();
    let shard = tmp.path().join("toy.parquet");
    let img = png();
    let gens: Vec<i64> = (0..20).map(|i| if i % 2 == 0 { 0 } else { 4 }).collect();
    let batch = RecordBatch::try_from_iter(vec![
        (
            "image",
            Arc::new(BinaryArray::from(vec![Some(img.as_slice()); 20])) as ArrayRef,
        ),
        ("generator", Arc::new(Int64Array::from(gens)) as ArrayRef),
    ])
    .unwrap();
    let mut w =
        ArrowWriter::try_new(std::fs::File::create(&shard).unwrap(), batch.schema(), None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let ds: DatasetsFile = toml::from_str(SPEC).unwrap();
    let spec = ds.get("toy").unwrap();
    let params = FetchParams {
        dataset: "toy".into(),
        repo: "x/y".into(),
        per_class: 3,
        seed: 7,
        keep_prob: 1.0,
        max_shards: 1,
    };
    let out = tmp.path().join("out");
    let mut s = Sampler::new(spec, params, &out).unwrap();
    assert_eq!(s.sample_shard(&shard, 0).unwrap(), 6);
    // only 2 of the 5 named generators exist in this shard, so the sample is not complete
    assert!(!s.is_complete());
    assert_eq!(s.counts().get("Real"), Some(&3));
    let rows = s.into_rows();
    assert_eq!(
        rows.iter()
            .filter(|r| r.mode2.as_deref() == Some("midjourney"))
            .count(),
        3
    );
    assert!(out.join(&rows[0].path).exists());
    assert_eq!((rows[0].width, rows[0].height), (300, 300));

    write_manifest(&out, &rows).unwrap();
    assert_eq!(load_manifest(&out).unwrap().len(), 6);
}
