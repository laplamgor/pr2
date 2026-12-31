use crate::sources::post::{de_null_i32, de_null_string, de_null_u32};
use crate::sources::{
    ImagePost, ImageSource, SortOrder, SourceCapabilities, SourceConnector, SourceFuture,
    SourceRequest, TagSuggestionMode, shared_http_client,
};
use anyhow::{Context, Result};
use serde::Deserialize;

/// Connector for Danbooru's JSON API.
pub struct DanbooruConnector;

impl SourceConnector for DanbooruConnector {
    fn source(&self) -> ImageSource {
        ImageSource::Danbooru
    }

    fn base_url(&self) -> &'static str {
        ImageSource::Danbooru.base_url()
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            supports_search: true,
            search_placeholder: "Search tags (-exclude)...",
            tag_suggestions: TagSuggestionMode::Remote,
            tag_sync: false,
            supports_sort: true,
            supports_rating_filter: true,
            supports_clean_filter: true,
            ..SourceCapabilities::default()
        }
    }

    fn fetch_posts<'a>(
        &'a self,
        request: SourceRequest<'a>,
    ) -> SourceFuture<'a, Result<Vec<ImagePost>>> {
        Box::pin(async move { fetch_danbooru_posts(request).await })
    }

    fn autocomplete<'a>(&'a self, prefix: &'a str) -> SourceFuture<'a, Vec<(String, u8)>> {
        Box::pin(async move { fetch_danbooru_autocomplete(prefix).await.unwrap_or_default() })
    }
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

impl From<DanbooruRawPost> for ImagePost {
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
            title: String::new(),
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
            host: ImageSource::Danbooru,
        }
    }
}

async fn fetch_danbooru_posts(request: SourceRequest<'_>) -> Result<Vec<ImagePost>> {
    let client = shared_http_client();
    let SourceRequest {
        query: tags,
        page,
        limit,
        filter,
    } = request;
    let mut tag_list: Vec<String> = tags.split_whitespace().map(|s| s.to_string()).collect();

    let has_rating_tag = tag_list.iter().any(|t| t.starts_with("rating:"));
    let has_order_tag = tag_list.iter().any(|t| t.starts_with("order:"));

    if !has_rating_tag && filter.allow_safe && !filter.allow_questionable && !filter.allow_explicit {
        if tag_list.len() < 2 {
            tag_list.insert(0, "rating:g".to_string());
        }
    }

    if !has_order_tag && tag_list.len() < 2 {
        match filter.sort {
            SortOrder::Newest => {}
            SortOrder::TopScore => tag_list.push("order:score".to_string()),
            SortOrder::Random => tag_list.push("order:random".to_string()),
            SortOrder::Popular => tag_list.push("order:rank".to_string()),
        }
    }

    let joined_tags = tag_list.join(" ");
    let page_num = page.max(1);
    let lim = limit.clamp(1, 60);
    let url = format!("{}/posts.json", ImageSource::Danbooru.base_url());
    let raw: Vec<DanbooruRawPost> = client
        .get(&url)
        .query(&[
            ("tags", joined_tags.as_str()),
            ("page", &page_num.to_string()),
            ("limit", &lim.to_string()),
        ])
        .send()
        .await
        .with_context(|| format!("Request failed: {url}"))?
        .error_for_status()
        .with_context(|| "HTTP error from Danbooru")?
        .json()
        .await
        .with_context(|| "Failed to parse Danbooru JSON response")?;

    let neg_tags: Vec<&str> = tags
        .split_whitespace()
        .filter_map(|t| t.strip_prefix('-'))
        .filter(|t| !t.is_empty())
        .collect();

    Ok(raw
        .into_iter()
        .map(ImagePost::from)
        .filter(|p| {
            filter.matches(p)
                && (neg_tags.is_empty()
                    || !p.tags.split_whitespace().any(|t| {
                        neg_tags.iter().any(|n| n.eq_ignore_ascii_case(t))
                    }))
        })
        .collect())
}

/// Fetch live tag autocomplete suggestions from Danbooru `/autocomplete.json`.
async fn fetch_danbooru_autocomplete(prefix: &str) -> Result<Vec<(String, u8)>> {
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
    let url = format!("{}/autocomplete.json", ImageSource::Danbooru.base_url());
    let items: Vec<Item> = shared_http_client()
        .get(&url)
        .query(&[
            ("search[query]", clean),
            ("search[type]", "tag_query"),
            ("limit", "10"),
        ])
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
        let post: ImagePost = raw.into_iter().next().unwrap().into();
        assert_eq!(post.best_thumb_url(), "https://cdn.donmai.us/360.jpg");
        assert_eq!(post.best_view_url(), "https://cdn.donmai.us/sample.jpg");
        assert_eq!(post.file_url, "https://cdn.donmai.us/orig.png");
        assert_eq!(post.best_studio_url(), "https://cdn.donmai.us/orig.png");
    }
}
