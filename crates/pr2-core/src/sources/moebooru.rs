use crate::sources::{
    ImagePost, ImageSource, SortOrder, SourceCapabilities, SourceConnector, SourceFuture,
    SourceRequest, TagSuggestionMode, shared_http_client,
};
use anyhow::{Context, Result};
use serde::Deserialize;

/// Connector for Moebooru-API boards (Yande.re, Konachan.net).
pub struct MoebooruConnector {
    source: ImageSource,
}

impl MoebooruConnector {
    pub const fn new(source: ImageSource) -> Self {
        Self { source }
    }
}

impl SourceConnector for MoebooruConnector {
    fn source(&self) -> ImageSource {
        self.source
    }

    fn base_url(&self) -> &'static str {
        self.source.base_url()
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            supports_search: true,
            search_placeholder: "Search tags (-exclude)...",
            tag_suggestions: TagSuggestionMode::Cached,
            tag_sync: true,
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
        Box::pin(async move { fetch_moebooru_posts(self.source, request).await })
    }

    fn fetch_tag_summary<'a>(&'a self) -> SourceFuture<'a, Result<Vec<(String, u8)>>> {
        Box::pin(async move { fetch_moebooru_tag_summary(self.source).await })
    }
}

async fn fetch_moebooru_posts(
    host: ImageSource,
    request: SourceRequest<'_>,
) -> Result<Vec<ImagePost>> {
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

    let use_moebooru_popular = filter.sort == SortOrder::Popular
        && tag_list.is_empty()
        && page <= 1;

    if !has_rating_tag && filter.allow_safe && !filter.allow_questionable && !filter.allow_explicit {
        tag_list.insert(0, "rating:s".to_string());
    }

    if !has_order_tag && !use_moebooru_popular {
        match filter.sort {
            SortOrder::Newest => {}
            SortOrder::TopScore => tag_list.push("order:score".to_string()),
            SortOrder::Random => tag_list.push("order:random".to_string()),
            SortOrder::Popular => tag_list.push("order:score".to_string()),
        }
    }

    let joined_tags = tag_list.join(" ");
    let page_num = page.max(1);
    let lim = limit.clamp(1, 60);

    let (url, req) = if use_moebooru_popular {
        let url = format!("{}/post/popular_recent.json", host.base_url());
        let req = client.get(&url).query(&[("period", "1w")]);
        (url, req)
    } else {
        let url = format!("{}/post.json", host.base_url());
        let req = client.get(&url).query(&[
            ("tags", joined_tags.as_str()),
            ("page", &page_num.to_string()),
            ("limit", &lim.to_string()),
        ]);
        (url, req)
    };
    let mut posts: Vec<ImagePost> = req
        .send()
        .await
        .with_context(|| format!("Request failed: {url}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error from {}", host.label()))?
        .json()
        .await
        .with_context(|| format!("Failed to parse {} JSON response", host.label()))?;
    for p in &mut posts {
        p.host = host;
    }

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

/// Fetch Moebooru `/tag/summary.json` (same format as legacy PRPR's `TagDataBase.cs`).
async fn fetch_moebooru_tag_summary(host: ImageSource) -> Result<Vec<(String, u8)>> {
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
