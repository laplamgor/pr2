use anyhow::{Context, Result};
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::OnceLock;
use std::time::Duration;

/// Supported anime artwork boards (all verified live HTTP 200 without Cloudflare gates).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BooruHost {
    #[default]
    Yandere,
    Konachan,
    Danbooru,
}

impl BooruHost {
    pub const ALL: [BooruHost; 3] = [
        BooruHost::Yandere,
        BooruHost::Konachan,
        BooruHost::Danbooru,
    ];

    pub fn base_url(self) -> &'static str {
        match self {
            BooruHost::Yandere => "https://yande.re",
            // konachan.net serves clean JSON without Cloudflare challenge (unlike konachan.com).
            BooruHost::Konachan => "https://konachan.net",
            BooruHost::Danbooru => "https://danbooru.donmai.us",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BooruHost::Yandere => "Yande.re",
            BooruHost::Konachan => "Konachan",
            BooruHost::Danbooru => "Danbooru",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            BooruHost::Yandere => "yandere",
            BooruHost::Konachan => "konachan",
            BooruHost::Danbooru => "danbooru",
        }
    }

    pub fn from_slug(s: &str) -> Self {
        match s {
            "konachan" => BooruHost::Konachan,
            "danbooru" => BooruHost::Danbooru,
            _ => BooruHost::Yandere,
        }
    }
}

/// Wallpaper-oriented aspect ratio filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AspectFilter {
    #[default]
    Any,
    Desktop16x9,
    Ultrawide21x9,
    Portrait,
}

impl AspectFilter {
    pub const ALL: [AspectFilter; 4] = [
        Self::Any,
        Self::Desktop16x9,
        Self::Ultrawide21x9,
        Self::Portrait,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Any => "Any",
            Self::Desktop16x9 => "16:9+",
            Self::Ultrawide21x9 => "21:9+",
            Self::Portrait => "Portrait",
        }
    }
}

/// Minimum pixel resolution filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MinResolution {
    #[default]
    Any,
    Hd1080,
    Qhd1440,
    Uhd4k,
}

impl MinResolution {
    pub const ALL: [MinResolution; 4] = [Self::Any, Self::Hd1080, Self::Qhd1440, Self::Uhd4k];

    pub fn label(self) -> &'static str {
        match self {
            Self::Any => "Any",
            Self::Hd1080 => "1080p+",
            Self::Qhd1440 => "1440p+",
            Self::Uhd4k => "4K+",
        }
    }
}

/// Discovery sort order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SortOrder {
    #[default]
    Newest,
    TopScore,
    Popular,
    Random,
}

impl SortOrder {
    pub const ALL: [SortOrder; 4] = [Self::Newest, Self::TopScore, Self::Popular, Self::Random];

    pub fn label(self) -> &'static str {
        match self {
            Self::Newest => "Newest",
            Self::TopScore => "Score",
            Self::Popular => "Popular",
            Self::Random => "Random",
        }
    }
}

fn de_null_string<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

fn de_null_u32<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    Ok(Option::<u32>::deserialize(d)?.unwrap_or(0))
}

fn de_null_i32<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<i32, D::Error> {
    Ok(Option::<i32>::deserialize(d)?.unwrap_or(0))
}

/// Unified post metadata normalized across Yande.re, Konachan.net, and Danbooru.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BooruPost {
    pub id: u64,
    #[serde(default, deserialize_with = "de_null_string")]
    pub tags: String,
    #[serde(default, deserialize_with = "de_null_string")]
    pub rating: String,
    #[serde(default, deserialize_with = "de_null_i32")]
    pub score: i32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub width: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub height: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub sample_width: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub sample_height: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub jpeg_width: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    pub jpeg_height: u32,
    #[serde(default, deserialize_with = "de_null_string")]
    pub source: String,
    #[serde(default, deserialize_with = "de_null_string")]
    pub preview_url: String,
    #[serde(default, deserialize_with = "de_null_string")]
    pub sample_url: String,
    #[serde(default, deserialize_with = "de_null_string")]
    pub jpeg_url: String,
    #[serde(default, deserialize_with = "de_null_string")]
    pub file_url: String,
    #[serde(default)]
    pub host: BooruHost,
}

impl BooruPost {
    pub fn cache_key(&self) -> String {
        format!("{}_{}", self.host.slug(), self.id)
    }

    pub fn resolution_badge(&self) -> Option<&'static str> {
        let max_dim = self.width.max(self.height);
        if max_dim >= 3800 {
            Some("4K")
        } else if max_dim >= 2500 {
            Some("2K")
        } else if max_dim >= 1900 {
            Some("HD")
        } else {
            None
        }
    }

    /// Normalize raw source links (e.g. `i.pximg.net` -> `pixiv.net/artworks/<id>`), ported from PRPR.
    pub fn normalized_source_url(&self) -> Option<String> {
        let src = self.source.trim();
        if src.is_empty() {
            return None;
        }
        if src.contains("pximg.net/img-original/") || src.contains("pximg.net/img-master/") {
            if let Some(fname) = src.rsplit('/').next() {
                let id_part = fname.split('_').next().unwrap_or("");
                if !id_part.is_empty() && id_part.chars().all(|c| c.is_ascii_digit()) {
                    return Some(format!("https://www.pixiv.net/artworks/{id_part}"));
                }
            }
        }
        if src.starts_with("http://") || src.starts_with("https://") {
            Some(src.to_string())
        } else {
            None
        }
    }

    /// Best fast thumbnail URL for grid display.
    pub fn best_thumb_url(&self) -> &str {
        if !self.preview_url.is_empty() {
            &self.preview_url
        } else if !self.sample_url.is_empty() {
            &self.sample_url
        } else {
            &self.file_url
        }
    }

    /// Best high-resolution URL for Lightbox preview / 3D Studio.
    pub fn best_view_url(&self) -> &str {
        if !self.sample_url.is_empty() {
            &self.sample_url
        } else if !self.jpeg_url.is_empty() {
            &self.jpeg_url
        } else if !self.file_url.is_empty() {
            &self.file_url
        } else {
            &self.preview_url
        }
    }

    /// Best original lossless file URL for Download.
    pub fn best_download_url(&self) -> &str {
        if !self.file_url.is_empty() {
            &self.file_url
        } else {
            self.best_view_url()
        }
    }

    /// Best full-resolution URL for 3D Studio (prefers full-res JPEG over raw PNG/BMP).
    pub fn best_studio_url(&self) -> &str {
        if !self.jpeg_url.is_empty() {
            &self.jpeg_url
        } else if !self.file_url.is_empty() {
            &self.file_url
        } else if !self.sample_url.is_empty() {
            &self.sample_url
        } else {
            &self.preview_url
        }
    }

    /// Available deduplicated image resolutions ordered from smaller/faster to largest.
    pub fn studio_variants(&self) -> Vec<ImageVariant> {
        let mut out: Vec<ImageVariant> = Vec::new();
        let mut push_unique = |label: String, url: &str| {
            if url.is_empty() || out.iter().any(|v| v.url == url) {
                return;
            }
            out.push(ImageVariant {
                label,
                url: url.to_string(),
            });
        };

        let has_distinct_file = !self.file_url.is_empty() && self.file_url != self.jpeg_url;
        let has_jpeg = !self.jpeg_url.is_empty();

        if !self.sample_url.is_empty()
            && self.sample_url != self.jpeg_url
            && self.sample_url != self.file_url
        {
            let label = if self.sample_width > 0 && self.sample_height > 0 {
                format!("{}×{}", self.sample_width, self.sample_height)
            } else {
                "Sample".to_string()
            };
            push_unique(label, &self.sample_url);
        }

        if has_jpeg {
            let (jw, jh) = if self.jpeg_width > 0 && self.jpeg_height > 0 {
                (self.jpeg_width, self.jpeg_height)
            } else {
                (self.width, self.height)
            };
            let label = match (jw > 0 && jh > 0, has_distinct_file) {
                (true, true) => format!("{jw}×{jh} JPG"),
                (true, false) => format!("{jw}×{jh}"),
                (false, true) => "Full JPG".to_string(),
                (false, false) => "Full".to_string(),
            };
            push_unique(label, &self.jpeg_url);
        }

        if has_distinct_file {
            let ext = self
                .file_url
                .rsplit('.')
                .next()
                .and_then(|e| e.split('?').next())
                .map(|e| e.to_ascii_uppercase())
                .filter(|e| matches!(e.as_str(), "PNG" | "JPG" | "JPEG" | "WEBP" | "BMP" | "AVIF"));
            let label = match (self.width > 0 && self.height > 0, has_jpeg) {
                (true, true) => format!(
                    "{}×{} {}",
                    self.width,
                    self.height,
                    ext.as_deref().unwrap_or("Orig")
                ),
                (true, false) => format!("{}×{}", self.width, self.height),
                (false, true) => ext.unwrap_or_else(|| "Original".to_string()),
                (false, false) => "Original".to_string(),
            };
            push_unique(label, &self.file_url);
        }

        drop(push_unique);
        if out.is_empty() && !self.preview_url.is_empty() {
            out.push(ImageVariant {
                label: "Preview".to_string(),
                url: self.preview_url.clone(),
            });
        }
        out
    }
}

/// Selectable image resolution variant for opening in 3D Studio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageVariant {
    pub label: String,
    pub url: String,
}

#[derive(Debug, Deserialize)]
struct DanbooruVariant {
    #[serde(default, deserialize_with = "de_null_string")]
    r#type: String,
    #[serde(default, deserialize_with = "de_null_string")]
    url: String,
    #[serde(default, deserialize_with = "de_null_u32")]
    width: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    height: u32,
}

#[derive(Debug, Default, Deserialize)]
struct DanbooruMediaAsset {
    #[serde(default)]
    variants: Vec<DanbooruVariant>,
}

#[derive(Debug, Deserialize)]
struct DanbooruRawPost {
    id: u64,
    #[serde(default, deserialize_with = "de_null_string")]
    tag_string: String,
    #[serde(default, deserialize_with = "de_null_string")]
    rating: String,
    #[serde(default, deserialize_with = "de_null_i32")]
    score: i32,
    #[serde(default, deserialize_with = "de_null_u32")]
    image_width: u32,
    #[serde(default, deserialize_with = "de_null_u32")]
    image_height: u32,
    #[serde(default, deserialize_with = "de_null_string")]
    source: String,
    #[serde(default, deserialize_with = "de_null_string")]
    preview_file_url: String,
    #[serde(default, deserialize_with = "de_null_string")]
    large_file_url: String,
    #[serde(default, deserialize_with = "de_null_string")]
    file_url: String,
    #[serde(default)]
    media_asset: Option<DanbooruMediaAsset>,
}

impl From<DanbooruRawPost> for BooruPost {
    fn from(raw: DanbooruRawPost) -> Self {
        let rating = match raw.rating.as_str() {
            "g" | "s" => "s".to_string(),
            "q" => "q".to_string(),
            "e" => "e".to_string(),
            other => other.to_string(),
        };

        let mut preview_url = raw.preview_file_url;
        let mut sample_url = raw.large_file_url;
        let mut sample_width = 0u32;
        let mut sample_height = 0u32;
        let mut file_url = raw.file_url;

        if let Some(asset) = raw.media_asset {
            let find_variant = |kind: &str| {
                asset
                    .variants
                    .iter()
                    .find(|v| v.r#type == kind && !v.url.is_empty())
            };
            if let Some(v) = find_variant("360x360").or_else(|| find_variant("720x720")) {
                preview_url = v.url.clone();
            } else if preview_url.is_empty() {
                if let Some(v) = find_variant("180x180") {
                    preview_url = v.url.clone();
                }
            }
            if let Some(v) = find_variant("sample").or_else(|| find_variant("720x720")) {
                if sample_url.is_empty() {
                    sample_url = v.url.clone();
                }
                if sample_url == v.url {
                    sample_width = v.width;
                    sample_height = v.height;
                }
            }
            if file_url.is_empty() {
                if let Some(v) = find_variant("original") {
                    file_url = v.url.clone();
                }
            }
        }

        Self {
            id: raw.id,
            tags: raw.tag_string,
            rating,
            score: raw.score,
            width: raw.image_width,
            height: raw.image_height,
            sample_width,
            sample_height,
            jpeg_width: 0,
            jpeg_height: 0,
            source: raw.source,
            preview_url,
            sample_url,
            jpeg_url: String::new(),
            file_url,
            host: BooruHost::Danbooru,
        }
    }
}

const CLEAN_WALLPAPER_EXCLUDES: [&str; 9] = [
    "comic",
    "4koma",
    "manga",
    "sketch",
    "monochrome",
    "text",
    "watermark",
    "scan",
    "greyscale",
];

/// Wallpaper-first filter rules (upgraded from legacy PRPR's `PostFilter.cs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PostFilter {
    pub allow_safe: bool,
    pub allow_questionable: bool,
    pub allow_explicit: bool,
    pub aspect: AspectFilter,
    pub min_res: MinResolution,
    pub sort: SortOrder,
    pub clean_wallpaper: bool,
    pub blacklisted_tags: Vec<String>,
}

impl Default for PostFilter {
    fn default() -> Self {
        Self {
            allow_safe: true,
            allow_questionable: false,
            allow_explicit: false,
            aspect: AspectFilter::Any,
            min_res: MinResolution::Any,
            sort: SortOrder::Newest,
            clean_wallpaper: false,
            blacklisted_tags: Vec::new(),
        }
    }
}

impl PostFilter {
    pub fn active_count(&self) -> usize {
        let mut n = 0;
        if self.aspect != AspectFilter::Any {
            n += 1;
        }
        if self.min_res != MinResolution::Any {
            n += 1;
        }
        if self.sort != SortOrder::Newest {
            n += 1;
        }
        if self.clean_wallpaper {
            n += 1;
        }
        if self.allow_questionable || self.allow_explicit {
            n += 1;
        }
        n
    }

    pub fn rating_label(&self) -> &'static str {
        if self.allow_explicit {
            "All"
        } else if self.allow_questionable {
            "S+Q"
        } else {
            "Safe"
        }
    }

    pub fn matches(&self, post: &BooruPost) -> bool {
        if post.best_thumb_url().is_empty() {
            return false;
        }
        let rating_ok = match post.rating.as_str() {
            "s" | "g" => self.allow_safe,
            "q" => self.allow_questionable,
            "e" => self.allow_explicit,
            _ => false,
        };
        if !rating_ok {
            return false;
        }

        let aspect = post.width as f32 / post.height.max(1) as f32;
        let aspect_ok = match self.aspect {
            AspectFilter::Any => true,
            AspectFilter::Desktop16x9 => post.width >= post.height && aspect >= 1.45,
            AspectFilter::Ultrawide21x9 => aspect >= 2.05,
            AspectFilter::Portrait => post.height > post.width,
        };
        if !aspect_ok {
            return false;
        }

        let max_dim = post.width.max(post.height);
        let min_dim = post.width.min(post.height);
        let res_ok = match self.min_res {
            MinResolution::Any => true,
            MinResolution::Hd1080 => max_dim >= 1920 && min_dim >= 1000,
            MinResolution::Qhd1440 => max_dim >= 2560 && min_dim >= 1350,
            MinResolution::Uhd4k => max_dim >= 3840 && min_dim >= 2000,
        };
        if !res_ok {
            return false;
        }

        if self.clean_wallpaper {
            let dirty = post.tags.split_whitespace().any(|t| {
                CLEAN_WALLPAPER_EXCLUDES
                    .iter()
                    .any(|b| b.eq_ignore_ascii_case(t))
            });
            if dirty {
                return false;
            }
        }

        if !self.blacklisted_tags.is_empty() {
            let has_blocked = post.tags.split_whitespace().any(|t| {
                self.blacklisted_tags
                    .iter()
                    .any(|b| b.eq_ignore_ascii_case(t))
            });
            if has_blocked {
                return false;
            }
        }
        true
    }
}

/// Shared pooled HTTP client for fast multiplexed Booru JSON & thumbnail requests.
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

/// Fetch posts from Yande.re, Konachan.net, or Danbooru with server-side rating & sort support.
pub async fn fetch_posts(
    host: BooruHost,
    tags: &str,
    page: u32,
    limit: u32,
    filter: &PostFilter,
) -> Result<Vec<BooruPost>> {
    let client = shared_http_client();
    let mut tag_list: Vec<String> = tags.split_whitespace().map(|s| s.to_string()).collect();

    let has_rating_tag = tag_list.iter().any(|t| t.starts_with("rating:"));
    let has_order_tag = tag_list.iter().any(|t| t.starts_with("order:"));

    let use_moebooru_popular = matches!(host, BooruHost::Yandere | BooruHost::Konachan)
        && filter.sort == SortOrder::Popular
        && tag_list.is_empty()
        && page <= 1;

    if !has_rating_tag && filter.allow_safe && !filter.allow_questionable && !filter.allow_explicit {
        match host {
            BooruHost::Yandere | BooruHost::Konachan => {
                tag_list.insert(0, "rating:s".to_string());
            }
            BooruHost::Danbooru => {
                if tag_list.len() < 2 {
                    tag_list.insert(0, "rating:g".to_string());
                }
            }
        }
    }

    if !has_order_tag && !use_moebooru_popular {
        let can_add = match host {
            BooruHost::Danbooru => tag_list.len() < 2,
            _ => true,
        };
        if can_add {
            match filter.sort {
                SortOrder::Newest => {}
                SortOrder::TopScore => tag_list.push("order:score".to_string()),
                SortOrder::Random => tag_list.push("order:random".to_string()),
                SortOrder::Popular => match host {
                    BooruHost::Danbooru => tag_list.push("order:rank".to_string()),
                    _ => tag_list.push("order:score".to_string()),
                },
            }
        }
    }

    let joined_tags = tag_list.join("+");
    let page_num = page.max(1);
    let lim = limit.clamp(1, 60);

    let posts: Vec<BooruPost> = match host {
        BooruHost::Yandere | BooruHost::Konachan => {
            let url = if use_moebooru_popular {
                format!("{}/post/popular_recent.json?period=1w", host.base_url())
            } else {
                format!(
                    "{}/post.json?tags={}&page={}&limit={}",
                    host.base_url(),
                    joined_tags,
                    page_num,
                    lim
                )
            };
            let mut list: Vec<BooruPost> = client
                .get(&url)
                .send()
                .await
                .with_context(|| format!("Request failed: {url}"))?
                .error_for_status()
                .with_context(|| format!("HTTP error from {}", host.label()))?
                .json()
                .await
                .with_context(|| format!("Failed to parse {} JSON response", host.label()))?;
            for p in &mut list {
                p.host = host;
            }
            list
        }
        BooruHost::Danbooru => {
            let url = format!(
                "{}/posts.json?tags={}&page={}&limit={}",
                host.base_url(),
                joined_tags,
                page_num,
                lim
            );
            let raw: Vec<DanbooruRawPost> = client
                .get(&url)
                .send()
                .await
                .with_context(|| format!("Request failed: {url}"))?
                .error_for_status()
                .with_context(|| "HTTP error from Danbooru")?
                .json()
                .await
                .with_context(|| "Failed to parse Danbooru JSON response")?;
            raw.into_iter().map(BooruPost::from).collect()
        }
    };

    // Apply any negated `-tag` from query client-side as well.
    let neg_tags: Vec<&str> = tags
        .split_whitespace()
        .filter_map(|t| t.strip_prefix('-'))
        .filter(|t| !t.is_empty())
        .collect();

    Ok(posts
        .into_iter()
        .filter(|p| {
            filter.matches(p)
                && (neg_tags.is_empty()
                    || !p.tags.split_whitespace().any(|t| {
                        neg_tags.iter().any(|n| n.eq_ignore_ascii_case(t))
                    }))
        })
        .collect())
}

/// Download raw JPEG/PNG/WebP bytes with board-appropriate Referer header.
pub async fn download_image_bytes(url: &str, host: BooruHost) -> Result<Vec<u8>> {
    let client = shared_http_client();
    let bytes = client
        .get(url)
        .header("Referer", format!("{}/", host.base_url()))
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

/// Fetch Moebooru `/tag/summary.json` (same format as legacy PRPR's `TagDataBase.cs`).
pub async fn fetch_moebooru_tag_summary(host: BooruHost) -> Result<Vec<(String, u8)>> {
    #[derive(Deserialize)]
    struct Summary {
        #[serde(default)]
        data: String,
    }
    let url = format!("{}/tag/summary.json", host.base_url());
    let summary: Summary = shared_http_client()
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let mut out = Vec::new();
    for item in summary.data.split(' ') {
        let mut parts = item.split('`');
        let (Some(ty), Some(name)) = (parts.next(), parts.next()) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let tag_type = ty.parse::<u8>().unwrap_or(0);
        out.push((name.to_string(), tag_type));
    }
    Ok(out)
}

/// Fetch live tag autocomplete suggestions from Danbooru `/autocomplete.json`.
pub async fn fetch_danbooru_autocomplete(prefix: &str) -> Result<Vec<(String, u8)>> {
    #[derive(Deserialize)]
    struct Item {
        #[serde(default)]
        value: String,
        #[serde(default)]
        category: u8,
    }
    let clean = prefix.trim();
    if clean.len() < 2 {
        return Ok(Vec::new());
    }
    let url = format!(
        "https://danbooru.donmai.us/autocomplete.json?search[query]={clean}&search[type]=tag_query&limit=10"
    );
    let items: Vec<Item> = shared_http_client()
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(items.into_iter().map(|i| (i.value, i.category)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_post() -> BooruPost {
        BooruPost {
            id: 1,
            tags: "landscape sunset".into(),
            rating: "s".into(),
            score: 42,
            width: 3840,
            height: 2160,
            sample_width: 0,
            sample_height: 0,
            jpeg_width: 0,
            jpeg_height: 0,
            source: "https://i.pximg.net/img-original/img/2026/01/01/123456789_p0.png".into(),
            preview_url: "https://example.com/p.jpg".into(),
            sample_url: String::new(),
            jpeg_url: String::new(),
            file_url: String::new(),
            host: BooruHost::Yandere,
        }
    }

    #[test]
    fn post_filter_enforces_rating_aspect_res_and_clean() {
        let mut filter = PostFilter::default();
        filter.aspect = AspectFilter::Desktop16x9;
        filter.min_res = MinResolution::Uhd4k;
        filter.clean_wallpaper = true;

        let good = sample_post();
        let portrait = BooruPost { width: 1200, height: 2000, ..good.clone() };
        let small = BooruPost { width: 1280, height: 720, ..good.clone() };
        let comic = BooruPost { tags: "landscape comic".into(), ..good.clone() };
        let nsfw = BooruPost { rating: "e".into(), ..good.clone() };

        assert!(filter.matches(&good));
        assert!(!filter.matches(&portrait));
        assert!(!filter.matches(&small));
        assert!(!filter.matches(&comic));
        assert!(!filter.matches(&nsfw));
    }

    #[test]
    fn normalizes_pixiv_source_url() {
        let post = sample_post();
        assert_eq!(
            post.normalized_source_url().as_deref(),
            Some("https://www.pixiv.net/artworks/123456789")
        );
    }

    #[test]
    fn parses_moebooru_with_null_fields() {
        let json = r#"[
            {"id":123,"tags":null,"rating":"s","score":null,"width":1920,"height":1080,
             "preview_url":"https://assets.yande.re/p.jpg","sample_url":null,"jpeg_url":null,"file_url":"https://files.yande.re/f.png"}
        ]"#;
        let parsed: Vec<BooruPost> = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].id, 123);
        assert_eq!(parsed[0].sample_url, "");
    }

    #[test]
    fn parses_danbooru_media_asset_variants() {
        let json = r#"[
            {"id":1001,"tag_string":"scenery","rating":"g","score":12,
             "image_width":1920,"image_height":1080,
             "preview_file_url":null,"large_file_url":null,"file_url":null,
             "media_asset":{"variants":[
                 {"type":"180x180","url":"https://cdn.donmai.us/180.jpg"},
                 {"type":"360x360","url":"https://cdn.donmai.us/360.jpg"},
                 {"type":"sample","url":"https://cdn.donmai.us/sample.jpg"},
                 {"type":"original","url":"https://cdn.donmai.us/orig.png"}
             ]}}
        ]"#;
        let raw: Vec<DanbooruRawPost> = serde_json::from_str(json).unwrap();
        let post: BooruPost = raw.into_iter().next().unwrap().into();
        assert_eq!(post.best_thumb_url(), "https://cdn.donmai.us/360.jpg");
        assert_eq!(post.best_view_url(), "https://cdn.donmai.us/sample.jpg");
        assert_eq!(post.file_url, "https://cdn.donmai.us/orig.png");
        assert_eq!(post.best_studio_url(), "https://cdn.donmai.us/orig.png");
    }

    #[test]
    fn best_studio_url_prefers_full_res_jpeg_on_moebooru() {
        let mut post = sample_post();
        post.sample_url = "https://example.com/sample.jpg".into();
        post.jpeg_url = "https://example.com/full.jpg".into();
        post.file_url = "https://example.com/raw.png".into();
        assert_eq!(post.best_studio_url(), "https://example.com/full.jpg");

        post.jpeg_url.clear();
        assert_eq!(post.best_studio_url(), "https://example.com/raw.png");

        post.file_url.clear();
        assert_eq!(post.best_studio_url(), "https://example.com/sample.jpg");
    }

    #[test]
    fn studio_variants_lists_and_deduplicates_resolutions() {
        let mut post = sample_post();
        post.sample_url = "https://example.com/sample.jpg".into();
        post.sample_width = 1500;
        post.sample_height = 844;
        post.jpeg_url = "https://example.com/full.jpg".into();
        post.jpeg_width = 3840;
        post.jpeg_height = 2160;
        post.file_url = "https://example.com/raw.png".into();

        let vars = post.studio_variants();
        assert_eq!(vars.len(), 3);
        assert_eq!(vars[0].label, "1500×844");
        assert_eq!(vars[0].url, "https://example.com/sample.jpg");
        assert_eq!(vars[1].label, "3840×2160 JPG");
        assert_eq!(vars[1].url, "https://example.com/full.jpg");
        assert_eq!(vars[2].label, "3840×2160 PNG");
        assert_eq!(vars[2].url, "https://example.com/raw.png");

        // Deduplicates when jpeg_url == file_url
        post.file_url = post.jpeg_url.clone();
        let dedup = post.studio_variants();
        assert_eq!(dedup.len(), 2);
        assert_eq!(dedup[1].label, "3840×2160");
    }
}
