use bevy::asset::Asset;
use bevy::reflect::TypePath;
use tvol_core::format::TvolAssetData;

/// CPU-side `.tvol` asset loaded by [`crate::loader::TvolLoader`].
#[derive(Asset, TypePath, Clone, Debug)]
pub struct TvolAsset {
    pub data: TvolAssetData,
}

impl TvolAsset {
    pub fn new(data: TvolAssetData) -> Self {
        Self { data }
    }
}
