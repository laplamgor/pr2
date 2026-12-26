//! Backwards-compatible re-exports for the former booru-only API.
//!
//! New code should use [`crate::sources`] with [`crate::sources::ImageSource`]
//! and [`crate::sources::ImagePost`].

pub use crate::sources::post::{
    AspectFilter, BooruPost, ImagePost, ImageVariant, MinResolution, PostFilter, SortOrder,
};
pub use crate::sources::{
    ImageSource as BooruHost, SourceCapabilities, TagSuggestionMode, autocomplete_suggestions,
    connector_for, download_image_bytes, fetch_posts, fetch_source_autocomplete,
    fetch_source_tags, shared_http_client,
};

pub async fn fetch_moebooru_tag_summary(
    host: BooruHost,
) -> anyhow::Result<Vec<(String, u8)>> {
    crate::sources::fetch_source_tags(host).await
}

pub async fn fetch_danbooru_autocomplete(prefix: &str) -> anyhow::Result<Vec<(String, u8)>> {
    crate::sources::fetch_source_autocomplete(crate::sources::ImageSource::Danbooru, prefix).await
}
