//! Pluggable image-source connectors.
//!
//! Each supported website is represented by an [`ImageSource`] id and a
//! [`SourceConnector`] implementation. The rest of the application talks only
//! to the generic connector interface (`fetch_posts`, `download_image_bytes`,
//! tag sync, autocomplete) and reads [`SourceCapabilities`] to adapt the UI.

pub mod bing;
pub mod danbooru;
pub mod moebooru;
pub mod post;

use crate::sources::bing::BingWallpaperConnector;
use crate::sources::danbooru::DanbooruConnector;
use crate::sources::moebooru::MoebooruConnector;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;
use std::time::Duration;

pub use post::{
    AspectFilter, ImagePost, ImageVariant, MinResolution, PostFilter, SortOrder,
};

/// Stable identifier for an image source website.
///
/// Variant names are kept serialization-compatible with the previous
/// `BooruHost` enum so persisted Favorites / History / Smart Albums continue
/// to load without migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ImageSource {
    #[default]
    Yandere,
    Konachan,
    Danbooru,
    BingWallpaper,
}

impl ImageSource {
    pub const ALL: [ImageSource; 4] = [
        ImageSource::Yandere,
        ImageSource::Konachan,
        ImageSource::Danbooru,
        ImageSource::BingWallpaper,
    ];

    pub fn base_url(self) -> &'static str {
        match self {
            ImageSource::Yandere => "https://yande.re",
            // konachan.net serves clean JSON without Cloudflare challenge (unlike konachan.com).
            ImageSource::Konachan => "https://konachan.net",
            ImageSource::Danbooru => "https://danbooru.donmai.us",
            ImageSource::BingWallpaper => "https://bingwallpaper.anerg.com",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ImageSource::Yandere => "Yande.re",
            ImageSource::Konachan => "Konachan",
            ImageSource::Danbooru => "Danbooru",
            ImageSource::BingWallpaper => "Bing Wallpaper",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ImageSource::Yandere => "yandere",
            ImageSource::Konachan => "konachan",
            ImageSource::Danbooru => "danbooru",
            ImageSource::BingWallpaper => "bing",
        }
    }

    pub fn from_slug(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "konachan" => ImageSource::Konachan,
            "danbooru" => ImageSource::Danbooru,
            "bing" | "bingwallpaper" | "bing_wallpaper" => ImageSource::BingWallpaper,
            _ => ImageSource::Yandere,
        }
    }

    pub fn capabilities(self) -> SourceCapabilities {
        connector_for(self).capabilities()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagSuggestionMode {
    /// Source has no tag/autocomplete concept.
    None,
    /// Autocomplete comes from the locally synced tag cache.
    Cached,
    /// Autocomplete is queried live from the website.
    Remote,
}

/// A selectable source query preset (e.g. Bing country editions). Selecting
/// one replaces the source query with `query`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceChoice {
    pub label: &'static str,
    pub query: &'static str,
}

/// Feature flags a source exposes so the UI can adapt without host-specific
/// `match` statements. Unsupported features should be hidden/disabled rather
/// than emulated with local fake search or tag parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceCapabilities {
    /// Whether the website supports user-entered search/tag queries.
    pub supports_search: bool,
    pub search_placeholder: &'static str,
    /// Optional source query presets rendered as selectable pills.
    pub query_presets_label: &'static str,
    pub query_presets: &'static [SourceChoice],
    pub tag_suggestions: TagSuggestionMode,
    pub tag_sync: bool,
    pub supports_sort: bool,
    pub supports_rating_filter: bool,
    pub supports_clean_filter: bool,
}

impl Default for SourceCapabilities {
    fn default() -> Self {
        Self {
            supports_search: true,
            search_placeholder: "Search tags (-exclude)...",
            query_presets_label: "",
            query_presets: &[],
            tag_suggestions: TagSuggestionMode::Cached,
            tag_sync: true,
            supports_sort: true,
            supports_rating_filter: true,
            supports_clean_filter: true,
        }
    }
}

/// Inputs for a paginated source query.
pub struct SourceRequest<'a> {
    pub query: &'a str,
    pub page: u32,
    pub limit: u32,
    pub filter: &'a PostFilter,
}

pub type SourceFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Website-agnostic connector interface.
pub trait SourceConnector: Send + Sync {
    fn source(&self) -> ImageSource;
    fn base_url(&self) -> &'static str;
    fn capabilities(&self) -> SourceCapabilities;

    fn fetch_posts<'a>(
        &'a self,
        request: SourceRequest<'a>,
    ) -> SourceFuture<'a, Result<Vec<ImagePost>>>;

    /// Download the source's tag database for offline autocomplete.
    fn fetch_tag_summary<'a>(&'a self) -> SourceFuture<'a, Result<Vec<(String, u8)>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    /// Live remote autocomplete (only used when capability is `Remote`).
    fn autocomplete<'a>(&'a self, _prefix: &'a str) -> SourceFuture<'a, Vec<(String, u8)>> {
        Box::pin(async { Vec::new() })
    }
}

static YANDERE_CONNECTOR: MoebooruConnector = MoebooruConnector::new(ImageSource::Yandere);
static KONACHAN_CONNECTOR: MoebooruConnector = MoebooruConnector::new(ImageSource::Konachan);
static DANBOORU_CONNECTOR: DanbooruConnector = DanbooruConnector;
static BING_CONNECTOR: BingWallpaperConnector = BingWallpaperConnector;

/// Resolve the connector implementation for a source id.
pub fn connector_for(source: ImageSource) -> &'static dyn SourceConnector {
    match source {
        ImageSource::Yandere => &YANDERE_CONNECTOR,
        ImageSource::Konachan => &KONACHAN_CONNECTOR,
        ImageSource::Danbooru => &DANBOORU_CONNECTOR,
        ImageSource::BingWallpaper => &BING_CONNECTOR,
    }
}

/// Fetch posts from any supported source using its connector.
pub async fn fetch_posts(
    source: ImageSource,
    query: &str,
    page: u32,
    limit: u32,
    filter: &PostFilter,
) -> Result<Vec<ImagePost>> {
    connector_for(source)
        .fetch_posts(SourceRequest {
            query,
            page,
            limit,
            filter,
        })
        .await
}

/// Fetch the tag summary for a source that supports cached tag sync.
pub async fn fetch_source_tags(source: ImageSource) -> Result<Vec<(String, u8)>> {
    connector_for(source).fetch_tag_summary().await
}

/// Fetch live autocomplete suggestions for a source that supports it.
pub async fn fetch_source_autocomplete(
    source: ImageSource,
    prefix: &str,
) -> Result<Vec<(String, u8)>> {
    Ok(connector_for(source).autocomplete(prefix).await)
}

/// Fetch autocomplete suggestions as a non-failing convenience for UI callers.
pub async fn autocomplete_suggestions(source: ImageSource, prefix: &str) -> Vec<(String, u8)> {
    fetch_source_autocomplete(source, prefix).await.unwrap_or_default()
}

/// Shared pooled HTTP client for fast multiplexed source requests.
pub fn shared_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                // Honest non-browser User-Agent avoids Cloudflare 403 challenges on Danbooru.
                .user_agent("pr2-desktop/0.1")
                .timeout(Duration::from_secs(60))
                .build()
                .expect("Failed to build reqwest client")
        })
        .clone()
}

/// Download raw JPEG/PNG/WebP bytes with source-appropriate Referer header.
pub async fn download_image_bytes(url: &str, source: ImageSource) -> Result<Vec<u8>> {
    let connector = connector_for(source);
    let bytes = shared_http_client()
        .get(url)
        .header("Referer", format!("{}/", connector.base_url()))
        .send()
        .await
        .with_context(|| format!("Image request failed: {url}"))?
        .error_for_status()
        .with_context(|| format!("Image HTTP error: {url}"))?
        .bytes()
        .await
        .context("Failed to read image bytes")?;
    Ok(bytes.to_vec())
}

/// Parse an HTTP text response with consistent error context.
pub(crate) async fn fetch_text(url: &str, source_label: &str) -> Result<String> {
    shared_http_client()
        .get(url)
        .send()
        .await
        .with_context(|| format!("Request failed: {url}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error from {source_label}"))?
        .text()
        .await
        .with_context(|| format!("Failed to read {source_label} response"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_slugs_are_backwards_compatible_and_include_bing() {
        assert_eq!(ImageSource::from_slug("yandere"), ImageSource::Yandere);
        assert_eq!(ImageSource::from_slug("konachan"), ImageSource::Konachan);
        assert_eq!(ImageSource::from_slug("danbooru"), ImageSource::Danbooru);
        assert_eq!(ImageSource::from_slug("bing"), ImageSource::BingWallpaper);
        assert_eq!(ImageSource::BingWallpaper.slug(), "bing");
        assert_eq!(
            ImageSource::BingWallpaper.capabilities().tag_suggestions,
            TagSuggestionMode::None
        );
        assert!(!ImageSource::BingWallpaper.capabilities().supports_search);
        assert!(!ImageSource::BingWallpaper.capabilities().supports_sort);
        assert!(ImageSource::Yandere.capabilities().supports_sort);
        assert!(ImageSource::Yandere.capabilities().supports_search);
    }
}
