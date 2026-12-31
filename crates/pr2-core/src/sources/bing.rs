use crate::sources::{
    ImagePost, ImageSource, SourceCapabilities, SourceChoice, SourceConnector, SourceFuture,
    SourceRequest, TagSuggestionMode, fetch_text,
};
use anyhow::Result;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Connector for the server-rendered Bing Wallpaper Archive
/// (<https://bingwallpaper.anerg.com>).
pub struct BingWallpaperConnector;

const DEFAULT_EDITION: &str = "us";
const PAGE_CACHE_TTL: Duration = Duration::from_secs(600);
const MAX_BLOCKS_PER_FETCH: usize = 12;
const DEFAULT_WIDTH: u32 = 3840;
const DEFAULT_HEIGHT: u32 = 2160;

static BING_EDITIONS: [SourceChoice; 11] = [
    SourceChoice { label: "US", query: "edition:us" },
    SourceChoice { label: "UK", query: "edition:uk" },
    SourceChoice { label: "Australia", query: "edition:au" },
    SourceChoice { label: "Canada", query: "edition:ca" },
    SourceChoice { label: "China", query: "edition:cn" },
    SourceChoice { label: "France", query: "edition:fr" },
    SourceChoice { label: "Germany", query: "edition:de" },
    SourceChoice { label: "Italy", query: "edition:it" },
    SourceChoice { label: "Japan", query: "edition:jp" },
    SourceChoice { label: "New Zealand", query: "edition:nz" },
    SourceChoice { label: "Spain", query: "edition:es" },
];

impl SourceConnector for BingWallpaperConnector {
    fn source(&self) -> ImageSource {
        ImageSource::BingWallpaper
    }

    fn base_url(&self) -> &'static str {
        ImageSource::BingWallpaper.base_url()
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            // Bing Wallpaper Archive has no search or tag system; only browse
            // its country editions and monthly archive pages.
            supports_search: false,
            search_placeholder: "",
            query_presets_label: "Edition",
            query_presets: &BING_EDITIONS,
            tag_suggestions: TagSuggestionMode::None,
            tag_sync: false,
            supports_sort: false,
            supports_rating_filter: false,
            supports_clean_filter: false,
        }
    }

    fn fetch_posts<'a>(
        &'a self,
        request: SourceRequest<'a>,
    ) -> SourceFuture<'a, Result<Vec<ImagePost>>> {
        Box::pin(async move { fetch_bing_posts(request).await })
    }
}

struct BingQuery {
    edition: &'static str,
}

impl BingQuery {
    fn parse(query: &str) -> Self {
        let mut edition = DEFAULT_EDITION;
        for token in query.split_whitespace() {
            let Some((key, value)) = token.split_once(':') else {
                continue;
            };
            let is_edition_key = key.eq_ignore_ascii_case("edition")
                || key.eq_ignore_ascii_case("country");
            if is_edition_key {
                if let Some(code) = normalize_edition(value) {
                    edition = code;
                }
            }
        }
        Self { edition }
    }
}

fn normalize_edition(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "au" | "australia" => Some("au"),
        "ca" | "canada" => Some("ca"),
        "cn" | "china" | "zh" | "zh-cn" => Some("cn"),
        "de" | "germany" | "de-de" => Some("de"),
        "es" | "spain" | "es-es" => Some("es"),
        "fr" | "france" | "fr-fr" => Some("fr"),
        "it" | "italy" | "it-it" => Some("it"),
        "jp" | "japan" | "ja" | "ja-jp" => Some("jp"),
        "nz" | "newzealand" | "new-zealand" | "en-nz" => Some("nz"),
        "uk" | "gb" | "unitedkingdom" | "united-kingdom" | "en-gb" => Some("uk"),
        "us" | "usa" | "unitedstates" | "united-states" | "en-us" => Some("us"),
        _ => None,
    }
}

async fn fetch_bing_posts(request: SourceRequest<'_>) -> Result<Vec<ImagePost>> {
    let SourceRequest {
        query,
        page,
        limit,
        filter,
    } = request;
    let parsed = BingQuery::parse(query);
    let page_size = limit.clamp(1, 60) as usize;
    let start = (page.max(1) as usize - 1) * page_size;
    let need = start + page_size;

    let base = ImageSource::BingWallpaper.base_url();
    let home_url = if parsed.edition == "us" {
        format!("{base}/")
    } else {
        format!("{base}/{}", parsed.edition)
    };
    let home_html = fetch_cached(&home_url, "Bing Wallpaper").await?;

    let mut collected: Vec<ImagePost> = Vec::new();
    let mut seen_ids: HashSet<u64> = HashSet::new();
    let mut blocks_fetched = 0usize;

    filter_bing_block(
        parse_cards(&home_html, parsed.edition),
        filter,
        &mut seen_ids,
        &mut collected,
    );
    blocks_fetched += 1;

    if collected.len() < need {
        let included_months = months_in_home(&home_html);
        let archive_months = archive_months(&home_html, parsed.edition);
        let caps = ImageSource::BingWallpaper.capabilities();
        let unfiltered =
            filter.active_count_for(Some(&caps)) == 0 && filter.blacklisted_tags.is_empty();
        let max_blocks = if unfiltered {
            usize::MAX
        } else {
            MAX_BLOCKS_PER_FETCH
        };
        for month in archive_months
            .into_iter()
            .filter(|month| !included_months.contains(month))
        {
            if collected.len() >= need || blocks_fetched >= max_blocks {
                break;
            }
            let url = format!("{base}/archive/{}/{}", parsed.edition, month);
            let html = fetch_cached(&url, "Bing Wallpaper").await?;
            filter_bing_block(
                parse_cards(&html, parsed.edition),
                filter,
                &mut seen_ids,
                &mut collected,
            );
            blocks_fetched += 1;
        }
    }

    Ok(collected.into_iter().skip(start).take(page_size).collect())
}

fn filter_bing_block(
    posts: Vec<ImagePost>,
    filter: &crate::sources::PostFilter,
    seen_ids: &mut HashSet<u64>,
    out: &mut Vec<ImagePost>,
) {
    for post in posts {
        if seen_ids.insert(post.id) && filter.matches(&post) {
            out.push(post);
        }
    }
}

fn parse_cards(html: &str, fallback_edition: &str) -> Vec<ImagePost> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut search_from = 0usize;
    const MARKER: &str = "class=\"wallpaper-card\"";

    while let Some(rel) = html[search_from..].find(MARKER) {
        let marker_pos = search_from + rel;
        let Some(open_rel) = html[..marker_pos].rfind("<a ") else {
            search_from = marker_pos + MARKER.len();
            continue;
        };
        let open_end = html[marker_pos..]
            .find('>')
            .map(|v| marker_pos + v)
            .unwrap_or(marker_pos);
        let close_end = html[open_end..]
            .find("</a>")
            .map(|v| open_end + v + 4)
            .unwrap_or(html.len());
        let block = &html[open_rel..close_end.min(html.len())];
        let open_tag = &html[open_rel..=open_end.min(html.len().saturating_sub(1))];
        search_from = close_end.max(marker_pos + MARKER.len());

        let Some(href) = extract_attr(open_tag, "href") else {
            continue;
        };
        if !href.starts_with("/detail/") || !seen.insert(href.clone()) {
            continue;
        }
        let slug = href.rsplit('/').next().unwrap_or("").to_string();
        if slug.is_empty() {
            continue;
        }
        let edition = href
            .trim_start_matches("/detail/")
            .split('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_edition);

        let img_tag = find_tag(block, "<img").unwrap_or("");
        let thumb_url = extract_attr(img_tag, "src")
            .or_else(|| {
                extract_attr(img_tag, "srcset")
                    .and_then(|s| s.split(',').next().map(|v| v.trim().to_string()))
                    .and_then(|v| v.split_whitespace().next().map(|s| s.to_string()))
            })
            .unwrap_or_default();
        if thumb_url.is_empty() {
            continue;
        }
        let raw_url = raw_url_from_imgproxy(&thumb_url).unwrap_or_else(|| thumb_url.clone());

        let caption = extract_caption(block);
        let aria = extract_attr(open_tag, "aria-label").unwrap_or_default();
        let aria = aria.strip_prefix("View ").unwrap_or(&aria).trim().to_string();
        let title = if !caption.is_empty() {
            caption
        } else if !aria.is_empty() {
            aria
        } else {
            slug.clone()
        };

        let (width, height) = resolution_from_slug(&slug).unwrap_or((DEFAULT_WIDTH, DEFAULT_HEIGHT));
        let id = stable_hash(&format!("{edition}/{slug}"));
        let source_url = format!("{}{}", ImageSource::BingWallpaper.base_url(), href);

        out.push(ImagePost {
            id,
            title,
            tags: archive_tag_from_url(&raw_url),
            rating: "s".to_string(),
            score: 0,
            width,
            height,
            sample_width: 0,
            sample_height: 0,
            jpeg_width: 0,
            jpeg_height: 0,
            source: source_url,
            preview_url: thumb_url,
            sample_url: String::new(),
            jpeg_url: String::new(),
            file_url: raw_url,
            host: ImageSource::BingWallpaper,
        });
    }
    out
}

fn find_tag<'a>(haystack: &'a str, start_marker: &str) -> Option<&'a str> {
    let start = haystack.find(start_marker)?;
    let end_rel = haystack[start..].find('>')?;
    Some(&haystack[start..=start + end_rel])
}

fn extract_caption(block: &str) -> String {
    const MARKER: &str = "class=\"wallpaper-caption\"";
    let Some(pos) = block.find(MARKER) else {
        return String::new();
    };
    let Some(gt_rel) = block[pos..].find('>') else {
        return String::new();
    };
    let start = pos + gt_rel + 1;
    let Some(end_rel) = block[start..].find("</span>") else {
        return String::new();
    };
    let raw = block[start..start + end_rel].trim();
    decode_html_entities(&strip_tags(raw))
}

fn strip_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let mut cursor = 0usize;
    while let Some(rel) = tag[cursor..].find(name) {
        let pos = cursor + rel;
        let before_ok = pos == 0 || bytes[pos - 1].is_ascii_whitespace();
        let after = pos + name.len();
        let mut j = after;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if before_ok && j < bytes.len() && bytes[j] == b'=' {
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                let quote = bytes[j] as char;
                let value_start = j + 1;
                if let Some(end_rel) = tag[value_start..].find(quote) {
                    let value = &tag[value_start..value_start + end_rel];
                    return Some(decode_html_entities(value));
                }
            }
        }
        cursor = pos + name.len();
    }
    None
}

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(idx) = rest.find('&') {
        out.push_str(&rest[..idx]);
        let after = &rest[idx..];
        if let Some(semi) = after.find(';').filter(|s| *s <= 12) {
            let entity = &after[1..semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "nbsp" => Some(' '),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16).ok().and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &after[1..];
    }
    out.push_str(rest);
    out
}

/// Decode the original upstream image URL embedded in an imgproxy path
/// (`.../w:600/<base64 chunks>/<name>.jpg`).
fn raw_url_from_imgproxy(imgproxy_url: &str) -> Option<String> {
    let path = imgproxy_url.split('?').next().unwrap_or(imgproxy_url);
    let segments: Vec<&str> = path.split('/').collect();
    let start = segments.iter().position(|s| s.starts_with("aHR0"))?;
    let mut encoded = segments[start..].join("");
    if let Some((prefix, _)) = encoded.rsplit_once('.') {
        encoded = prefix.to_string();
    }
    let decoded = decode_base64(&encoded)?;
    let url = String::from_utf8(decoded).ok()?;
    if url.starts_with("http://") || url.starts_with("https://") {
        Some(url)
    } else {
        None
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => (byte - b'A') as u32,
            b'a'..=b'z' => (byte - b'a' + 26) as u32,
            b'0'..=b'9' => (byte - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn archive_tag_from_url(url: &str) -> String {
    for segment in url.split('/') {
        if segment.len() == 6 && segment.bytes().all(|b| b.is_ascii_digit()) {
            return format!("{}-{}", &segment[..4], &segment[4..]);
        }
    }
    String::new()
}

fn resolution_from_slug(slug: &str) -> Option<(u32, u32)> {
    let tail = slug.rsplit('_').next()?;
    let (w, h) = tail.split_once('x')?;
    let width: u32 = w.parse().ok()?;
    let height: u32 = h.parse().ok()?;
    if (320..=10_000).contains(&width) && (200..=10_000).contains(&height) {
        Some((width, height))
    } else {
        None
    }
}

fn stable_hash(value: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn archive_months(html: &str, edition: &str) -> Vec<String> {
    let needle = format!("/archive/{edition}/");
    let mut months = BTreeSet::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find(&needle) {
        let start = cursor + rel + needle.len();
        if let Some(slice) = html.get(start..start + 6) {
            if slice.bytes().all(|b| b.is_ascii_digit()) {
                months.insert(slice.to_string());
            }
        }
        cursor = start;
    }
    months.into_iter().rev().collect()
}

fn months_in_home(html: &str) -> HashSet<String> {
    const MARKER: &str = "id=\"month-";
    let mut months = HashSet::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find(MARKER) {
        let start = cursor + rel + MARKER.len();
        if let Some(slice) = html.get(start..start + 6) {
            if slice.bytes().all(|b| b.is_ascii_digit()) {
                months.insert(slice.to_string());
            }
        }
        cursor = start;
    }
    months
}

fn page_cache() -> &'static Mutex<HashMap<String, (Instant, String)>> {
    static CACHE: OnceLock<Mutex<HashMap<String, (Instant, String)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cache_get(url: &str) -> Option<String> {
    let guard = page_cache().lock().ok()?;
    let (fetched_at, html) = guard.get(url)?;
    if fetched_at.elapsed() <= PAGE_CACHE_TTL {
        Some(html.clone())
    } else {
        None
    }
}

fn cache_put(url: &str, html: &str) {
    if let Ok(mut guard) = page_cache().lock() {
        if guard.len() > 96 {
            guard.clear();
        }
        guard.insert(url.to_string(), (Instant::now(), html.to_string()));
    }
}

async fn fetch_cached(url: &str, label: &str) -> Result<String> {
    if let Some(html) = cache_get(url) {
        return Ok(html);
    }
    let html = fetch_text(url, label).await?;
    cache_put(url, &html);
    Ok(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CARD: &str = r#"
<a class="wallpaper-card" href="/detail/us/DerbyshireSnow" aria-label="View Peak District National Park, Derbyshire, England">
    <div class="wallpaper-media">
        <img src="https://imgproxy.nanxiongnandi.com/KnHoOv6j3mbxAGjXvqfEqvXQs5gvitVhYilUduVjnGo/w:600/aHR0cHM6Ly9pbWcu/bmFueGlvbmduYW5k/aS5jb20vMjAyNjEy/L0RlcmJ5c2hpcmVT/bm93LmpwZw.jpg"
            width="600" height="338" alt="Peak District National Park, Derbyshire, England">
    </div>
    <span class="wallpaper-caption" lang="en-US">Peak District National Park, Derbyshire, England</span>
</a>
"#;

    #[test]
    fn parses_bing_card_and_decodes_original_image_url() {
        let posts = parse_cards(SAMPLE_CARD, "us");
        assert_eq!(posts.len(), 1);
        let post = &posts[0];
        assert_eq!(post.title, "Peak District National Park, Derbyshire, England");
        assert_eq!(post.tags, "2026-12");
        assert_eq!(post.host, ImageSource::BingWallpaper);
        assert_eq!(post.width, 3840);
        assert_eq!(post.height, 2160);
        assert_eq!(post.source, "https://bingwallpaper.anerg.com/detail/us/DerbyshireSnow");
        assert!(post.preview_url.contains("imgproxy.nanxiongnandi.com"));
        assert_eq!(
            post.file_url,
            "https://img.nanxiongnandi.com/202612/DerbyshireSnow.jpg"
        );
        assert_eq!(post.best_thumb_url(), post.preview_url);
        assert_eq!(post.best_view_url(), post.file_url);
        assert_eq!(post.best_studio_url(), post.file_url);
        assert_eq!(posts[0].studio_variants().len(), 1);
    }

    #[test]
    fn parses_resolution_suffix_and_html_entities() {
        assert_eq!(resolution_from_slug("ReddishEgret_1920x1080"), Some((1920, 1080)));
        assert_eq!(resolution_from_slug("DerbyshireSnow"), None);
        assert_eq!(
            decode_html_entities("Fisherman&#39;s Bastion &amp; &#34;Body&#34;"),
            "Fisherman's Bastion & \"Body\""
        );
    }

    #[test]
    fn parses_bing_query_edition_only() {
        let query = BingQuery::parse("edition:jp");
        assert_eq!(query.edition, "jp");

        let default = BingQuery::parse("");
        assert_eq!(default.edition, "us");

        // Bing has no text/tag search; non-edition tokens are ignored.
        let ignored = BingQuery::parse("sunset");
        assert_eq!(ignored.edition, "us");
    }

    #[test]
    fn extracts_sorted_archive_months_and_home_sections() {
        let home = r#"
            <h2 id="month-202612">December</h2>
            <h2 id="month-202611">November</h2>
            <a href="/archive/us/202612">Dec</a>
            <a href="/archive/us/202611">Nov</a>
            <a href="/archive/us/202610">Oct</a>
            <a href="/archive/us/200905">May</a>
        "#;
        assert_eq!(
            archive_months(home, "us"),
            vec!["202612", "202611", "202610", "200905"]
        );
        let included = months_in_home(home);
        assert!(included.contains("202612"));
        assert!(included.contains("202611"));
        assert!(!included.contains("202610"));
    }
}
