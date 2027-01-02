use stardist_rs::sample_patches::{get_valid_inds, sample_patches};
use stardist_rs::weights::{keras_conv2d_kernel_to_burn, keras_conv3d_kernel_to_burn};
use stardist_rs::{
    _grid_divisible, Block, BlockND, RaysCartesian, RaysExplicit, RaysGoldenSpiral, RaysSubDivide,
    RaysTetra, reorder_faces,
};

#[test]
fn dimensions_and_patch_centers_are_checked() {
    assert!(get_valid_inds(&[], &[], None).is_err());
    assert!(get_valid_inds(&[usize::MAX, 2], &[1, 1], None).is_err());
    assert!(
        sample_patches(
            &[&[0.; 9]],
            &[3, 3],
            &[3, 3],
            1,
            Some(&[vec![0], vec![0]]),
            0
        )
        .is_err()
    );
    assert!(keras_conv2d_kernel_to_burn([1, 1, 1, 2], &[1.]).is_err());
    assert!(keras_conv3d_kernel_to_burn([usize::MAX, 2, 1, 1, 1], &[]).is_err());
}

#[test]
fn malformed_ray_meshes_fail_before_rendering() {
    let rays = RaysExplicit::new(vec![[0.; 3]], vec![[0, 1, 2]]).into_rays();
    assert!(rays.volume(None).is_err());
    assert!(rays.surface(&[1.]).is_err());
    assert!(reorder_faces(&rays.vertices, &rays.faces).is_err());
    assert!(RaysSubDivide::split(&rays.vertices, &rays.faces).is_err());
    assert!(RaysTetra::new(usize::MAX).into_rays().is_err());
    assert!(RaysCartesian::new(usize::MAX, 2).into_rays().is_err());
    assert!(RaysGoldenSpiral::new(8, Some([1., 0., 1.])).is_err());
    assert!(stardist_rs::geometry::star_dist3d(&[1], [1; 3], &rays, [1; 3]).is_err());
}

#[test]
fn tile_chain_validation_and_long_freeze() {
    assert!(_grid_divisible(2, usize::MAX).is_err());
    assert!(Block::cover(4, 4, 0, usize::MAX, 1).is_err());
    let mut blocks = Block::cover(20_000, 1, 0, 0, 1).unwrap();
    for block in &mut blocks {
        block.frozen = false;
    }
    assert_eq!(blocks[19_999].start(&blocks), Ok(19_999));
    Block::freeze(&mut blocks, 0).unwrap();
    assert!(blocks[19_999].frozen);
    let mut cycle = Block::cover(1, 1, 0, 0, 1).unwrap();
    cycle[0].frozen = false;
    cycle[0].pred = Some(0);
    cycle[0].succ = Some(0);
    assert!(Block::chain(&cycle, 0).is_err());
    assert!(cycle[0].start(&cycle).is_err());
}

#[test]
fn late_tiles_use_predecessors_on_the_same_axis() {
    let tiles = BlockND::cover(&[48, 40], "YX", &[10; 2], &[2; 2], &[1; 2], &[1; 2]).unwrap();
    let last = tiles.last().unwrap();
    assert_eq!(last.is_responsible(&[4..6, 4..6], None), Ok(true));
    let y = Block::cover(48, 10, 2, 1, 1).unwrap();
    let x = Block::cover(40, 10, 2, 1, 1).unwrap();
    for tile in &tiles {
        for (axis, chain) in [&y, &x].iter().enumerate() {
            let block = &tile.blocks[axis];
            let reference = chain
                .iter()
                .find(|candidate| candidate.start == block.start)
                .unwrap();
            for i in 0..7 {
                let query = i..i + 1;
                assert_eq!(
                    tile.is_responsible(std::slice::from_ref(&query), Some(["Y", "X"][axis])),
                    reference.is_responsible(query, chain)
                );
            }
        }
    }
}

#[test]
fn invalid_padding_parameters_and_axes_return_errors() {
    use stardist_rs::model::{PadMode, StarDistPadAndCropResizer};
    let mut resize = StarDistPadAndCropResizer::new(vec![('X', 0)], PadMode::Constant, 0.);
    assert!(resize.before(&[0.], &[1], "X", &[2]).is_err());
    assert!(resize.before(&[0.], &[1], "Y", &[0]).is_err());
    assert!(resize.before(&[0.], &[1, 1], "é", &[1, 1]).is_err());
    assert!(resize.before(&[0.], &[1], "Y", &[usize::MAX]).is_err());
    assert!(stardist_rs::grid_divisible_patch_size(&[1], &[0]).is_err());
    assert!(stardist_rs::grid_divisible_patch_size(&[usize::MAX], &[2]).is_err());
}

#[test]
fn scaled_prediction_selects_classes_on_the_prediction_grid() {
    use stardist_rs::model::{StarDist2D, StarDist2DScale};
    let mut config =
        stardist_rs::Config2D::from_json_file("assets/models/examples/2D_demo/config.json")
            .unwrap();
    config.n_rays = 4;
    config.n_classes = Some(1);
    config.grid = [1, 1];
    let model = StarDist2D::new(config);
    let out = model
        ._instances_from_prediction(
            [4, 4],
            &[0., 0., 0., 1.],
            [2, 2],
            &[1.; 16],
            None,
            Some((&[0., 0., 0., 0., 0., 0., 0.1, 0.9], 2)),
            Some(0.5),
            None,
            false,
            Some(StarDist2DScale { y: 0.5, x: 0.5 }),
            Some([[0; 2]; 2]),
            true,
            true,
        )
        .unwrap();
    assert_eq!(out.points, vec![[2., 2.]]);
    assert_eq!(out.class_id, Some(vec![1]));
}

#[test]
fn sparse_label_colors_and_matches_do_not_depend_on_the_maximum_id() {
    use stardist_rs::plot::{match_labels, render_label};
    assert_eq!(
        match_labels(&[u32::MAX, 0], &[1, 2]).unwrap(),
        vec![u32::MAX, 1]
    );
    let colors = render_label(&[0, u32::MAX], [1, 2], None, None, 1., None, false).unwrap();
    assert_eq!(colors.len(), 2);
}

#[test]
fn filling_sparse_labels_preserves_original_ids() {
    let mut mask = [i32::MAX; 9];
    mask[4] = 0;
    assert_eq!(
        stardist_rs::fill_label_holes(&mask, &[3, 3]).unwrap(),
        vec![i32::MAX; 9]
    );
}

#[test]
fn model_rejects_dimensions_that_overflow_the_channel_count() {
    let mut config =
        stardist_rs::Config2D::from_json_file("assets/models/examples/2D_demo/config.json")
            .unwrap();
    config.unet_n_depth = usize::BITS as usize;
    assert!(stardist_rs::StarDist2D::new(config)._build().is_err());
}
