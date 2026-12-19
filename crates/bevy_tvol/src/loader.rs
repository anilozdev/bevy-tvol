use bevy::asset::io::Reader;
use bevy::asset::{AssetLoader, LoadContext};
use bevy::prelude::*;
use bevy::reflect::TypePath;
use thiserror::Error;
use tvol_core::deserialize_tvol;

use crate::asset::TvolAsset;

#[derive(Default, TypePath)]
pub struct TvolLoader;

#[non_exhaustive]
#[derive(Debug, Error)]
pub enum TvolLoaderError {
    #[error("could not read `.tvol` bytes: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid `.tvol` asset: {0}")]
    Format(#[from] tvol_core::TvolError),
}

impl AssetLoader for TvolLoader {
    type Asset = TvolAsset;
    type Settings = ();
    type Error = TvolLoaderError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &Self::Settings,
        _load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        let data = deserialize_tvol(&bytes)?;
        Ok(TvolAsset::new(data))
    }

    fn extensions(&self) -> &[&str] {
        &["tvol"]
    }
}
