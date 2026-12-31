use crate::sources::post::{ImagePost, PostFilter};
use crate::sources::ImageSource;
use crate::scene::RenderParams;
use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_THUMB_CACHE_BYTES: u64 = 256 * 1024 * 1024; // 256 MB LRU-ish disk cap

pub fn app_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("pr2")
}

pub fn scenes_dir() -> PathBuf {
    app_data_dir().join("scenes")
}

pub fn thumb_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("pr2")
        .join("thumbs")
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Persistent disk thumbnail cache so revisiting boards, Favorites, or History is instant.
#[derive(Debug, Clone)]
pub struct ThumbDiskCache {
    dir: PathBuf,
}

impl Default for ThumbDiskCache {
    fn default() -> Self {
        Self::new(thumb_cache_dir())
    }
}

impl ThumbDiskCache {
    pub fn new(dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        Self { dir }
    }

    fn path_for(&self, key: &str) -> PathBuf {
        let safe: String = key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        self.dir.join(format!("{safe}.img"))
    }

    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        std::fs::read(self.path_for(key)).ok()
    }

    pub fn put(&self, key: &str, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let _ = std::fs::create_dir_all(&self.dir);
        let _ = std::fs::write(self.path_for(key), bytes);
    }

    pub fn prune_if_needed(&self) {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total = 0u64;
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    let len = meta.len();
                    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                    total += len;
                    files.push((entry.path(), len, mtime));
                }
            }
        }
        if total <= MAX_THUMB_CACHE_BYTES {
            return;
        }
        files.sort_by_key(|(_, _, t)| *t);
        for (path, len, _) in files {
            if total <= MAX_THUMB_CACHE_BYTES * 3 / 4 {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrowseHistoryItem {
    pub post: ImagePost,
    pub viewed_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHistoryItem {
    pub id: i64,
    pub host: ImageSource,
    pub query: String,
    pub searched_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallpaperHistoryItem {
    pub id: i64,
    pub applied_at: i64,
    pub title: String,
    pub bg_color: Option<PathBuf>,
    pub bg_depth: Option<PathBuf>,
    pub fg_color: Option<PathBuf>,
    pub fg_depth: Option<PathBuf>,
    pub ai_color: Option<PathBuf>,
    pub ai_depth: Option<PathBuf>,
    pub thumb_path: Option<PathBuf>,
    pub params: RenderParams,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartAlbum {
    pub id: i64,
    pub name: String,
    pub host: ImageSource,
    pub query: String,
    pub filter: PostFilter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagSuggestion {
    pub name: String,
    pub tag_type: u8,
}

/// Embedded SQLite (WAL mode) persistence for Favorites, Browse History,
/// Search History, Wallpaper History, Smart Albums, and local Tag Autocomplete.
pub struct AppStorage {
    conn: Connection,
}

impl AppStorage {
    pub fn open_default() -> Result<Self> {
        let dir = app_data_dir();
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("Failed to create data dir {}", dir.display()))?;
        Self::open_path(&dir.join("pr2.db"))
    }

    pub fn open_path(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open SQLite DB {}", path.display()))?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        let storage = Self { conn };
        storage.init_schema()?;
        Ok(storage)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let storage = Self { conn };
        storage.init_schema()?;
        Ok(storage)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS favorites (
                cache_key TEXT PRIMARY KEY,
                host TEXT NOT NULL,
                post_id INTEGER NOT NULL,
                post_json TEXT NOT NULL,
                saved_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS browse_history (
                cache_key TEXT PRIMARY KEY,
                host TEXT NOT NULL,
                post_id INTEGER NOT NULL,
                post_json TEXT NOT NULL,
                viewed_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_browse_viewed ON browse_history(viewed_at DESC);

            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                host TEXT NOT NULL,
                query TEXT NOT NULL,
                searched_at INTEGER NOT NULL,
                UNIQUE(host, query)
            );
            CREATE INDEX IF NOT EXISTS idx_search_time ON search_history(searched_at DESC);

            CREATE TABLE IF NOT EXISTS wallpaper_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                applied_at INTEGER NOT NULL,
                title TEXT NOT NULL,
                bg_color TEXT,
                bg_depth TEXT,
                fg_color TEXT,
                fg_depth TEXT,
                ai_color TEXT,
                ai_depth TEXT,
                thumb_path TEXT,
                params_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_wp_applied ON wallpaper_history(applied_at DESC);

            CREATE TABLE IF NOT EXISTS smart_albums (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                host TEXT NOT NULL,
                query TEXT NOT NULL,
                filter_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tag_cache (
                host TEXT NOT NULL,
                name TEXT NOT NULL,
                tag_type INTEGER NOT NULL,
                PRIMARY KEY(host, name)
            );
            ",
        )?;
        // Migrate older databases that predate AI backfill columns.
        let has_ai_color: bool = self
            .conn
            .prepare("PRAGMA table_info(wallpaper_history)")
            .ok()
            .and_then(|mut stmt| {
                let names: Vec<String> = stmt
                    .query_map([], |row| row.get::<_, String>(1))
                    .ok()?
                    .flatten()
                    .collect();
                Some(names.iter().any(|n| n == "ai_color"))
            })
            .unwrap_or(false);
        if !has_ai_color {
            let _ = self.conn.execute_batch(
                "ALTER TABLE wallpaper_history ADD COLUMN ai_color TEXT;
                 ALTER TABLE wallpaper_history ADD COLUMN ai_depth TEXT;",
            );
        }
        Ok(())
    }

    // --- Favorites ---

    pub fn list_favorites(&self) -> Vec<ImagePost> {
        let Ok(mut stmt) = self
            .conn
            .prepare("SELECT post_json FROM favorites ORDER BY saved_at DESC")
        else {
            return Vec::new();
        };
        stmt.query_map([], |row| row.get::<_, String>(0))
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|j| serde_json::from_str::<ImagePost>(&j).ok())
            .collect()
    }

    pub fn toggle_favorite(&self, post: &ImagePost) -> bool {
        let key = post.cache_key();
        let exists: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM favorites WHERE cache_key = ?1)",
                params![key],
                |row| row.get(0),
            )
            .unwrap_or(false);
        if exists {
            let _ = self
                .conn
                .execute("DELETE FROM favorites WHERE cache_key = ?1", params![key]);
            false
        } else {
            if let Ok(json) = serde_json::to_string(post) {
                let _ = self.conn.execute(
                    "INSERT OR REPLACE INTO favorites(cache_key, host, post_id, post_json, saved_at)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![key, post.host.slug(), post.id as i64, json, now_unix()],
                );
            }
            true
        }
    }

    // --- Browse History ---

    pub fn record_browse(&self, post: &ImagePost) {
        if let Ok(json) = serde_json::to_string(post) {
            let _ = self.conn.execute(
                "INSERT OR REPLACE INTO browse_history(cache_key, host, post_id, post_json, viewed_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    post.cache_key(),
                    post.host.slug(),
                    post.id as i64,
                    json,
                    now_unix()
                ],
            );
        }
    }

    pub fn list_browse_history(&self, limit: usize) -> Vec<BrowseHistoryItem> {
        let Ok(mut stmt) = self
            .conn
            .prepare("SELECT post_json, viewed_at FROM browse_history ORDER BY viewed_at DESC, rowid DESC LIMIT ?1")
        else {
            return Vec::new();
        };
        stmt.query_map(params![limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|(json, viewed_at)| {
            serde_json::from_str::<ImagePost>(&json)
                .ok()
                .map(|post| BrowseHistoryItem { post, viewed_at })
        })
        .collect()
    }

    pub fn clear_browse_history(&self) {
        let _ = self.conn.execute("DELETE FROM browse_history", []);
    }

    // --- Search History ---

    pub fn record_search(&self, host: ImageSource, query: &str) {
        let q = query.trim();
        if q.is_empty() {
            return;
        }
        let _ = self.conn.execute(
            "INSERT INTO search_history(host, query, searched_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(host, query) DO UPDATE SET searched_at = excluded.searched_at",
            params![host.slug(), q, now_unix()],
        );
    }

    pub fn list_search_history(&self, limit: usize) -> Vec<SearchHistoryItem> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT id, host, query, searched_at FROM search_history ORDER BY searched_at DESC, id DESC LIMIT ?1",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![limit as i64], |row| {
            let host_slug: String = row.get(1)?;
            Ok(SearchHistoryItem {
                id: row.get(0)?,
                host: ImageSource::from_slug(&host_slug),
                query: row.get(2)?,
                searched_at: row.get(3)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn delete_search_history(&self, id: i64) {
        let _ = self
            .conn
            .execute("DELETE FROM search_history WHERE id = ?1", params![id]);
    }

    pub fn clear_search_history(&self) {
        let _ = self.conn.execute("DELETE FROM search_history", []);
    }

    // --- Wallpaper History ---

    pub fn record_wallpaper(&self, item: &WallpaperHistoryItem) -> Result<i64> {
        let params_json = serde_json::to_string(&item.params)?;
        let pstr = |p: &Option<PathBuf>| p.as_ref().map(|x| x.to_string_lossy().into_owned());
        self.conn.execute(
            "INSERT INTO wallpaper_history(applied_at, title, bg_color, bg_depth, fg_color, fg_depth, ai_color, ai_depth, thumb_path, params_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                if item.applied_at == 0 { now_unix() } else { item.applied_at },
                item.title,
                pstr(&item.bg_color),
                pstr(&item.bg_depth),
                pstr(&item.fg_color),
                pstr(&item.fg_depth),
                pstr(&item.ai_color),
                pstr(&item.ai_depth),
                pstr(&item.thumb_path),
                params_json,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list_wallpaper_history(&self, limit: usize) -> Vec<WallpaperHistoryItem> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT id, applied_at, title, bg_color, bg_depth, fg_color, fg_depth, ai_color, ai_depth, thumb_path, params_json
             FROM wallpaper_history ORDER BY applied_at DESC, id DESC LIMIT ?1",
        ) else {
            return Vec::new();
        };
        let to_path = |s: Option<String>| s.filter(|v| !v.is_empty()).map(PathBuf::from);
        stmt.query_map(params![limit as i64], |row| {
            let params_json: String = row.get(10)?;
            let params = serde_json::from_str::<RenderParams>(&params_json).unwrap_or_default();
            Ok(WallpaperHistoryItem {
                id: row.get(0)?,
                applied_at: row.get(1)?,
                title: row.get(2)?,
                bg_color: to_path(row.get(3)?),
                bg_depth: to_path(row.get(4)?),
                fg_color: to_path(row.get(5)?),
                fg_depth: to_path(row.get(6)?),
                ai_color: to_path(row.get(7)?),
                ai_depth: to_path(row.get(8)?),
                thumb_path: to_path(row.get(9)?),
                params,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn delete_wallpaper_history(&self, id: i64) {
        let _ = self
            .conn
            .execute("DELETE FROM wallpaper_history WHERE id = ?1", params![id]);
    }

    pub fn clear_wallpaper_history(&self) {
        let _ = self.conn.execute("DELETE FROM wallpaper_history", []);
    }

    // --- Smart Albums ---

    pub fn list_smart_albums(&self) -> Vec<SmartAlbum> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT id, name, host, query, filter_json FROM smart_albums ORDER BY created_at DESC, id DESC",
        ) else {
            return Vec::new();
        };
        stmt.query_map([], |row| {
            let host_slug: String = row.get(2)?;
            let filter_json: String = row.get(4)?;
            Ok(SmartAlbum {
                id: row.get(0)?,
                name: row.get(1)?,
                host: ImageSource::from_slug(&host_slug),
                query: row.get(3)?,
                filter: serde_json::from_str::<PostFilter>(&filter_json).unwrap_or_default(),
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn create_smart_album(
        &self,
        name: &str,
        host: ImageSource,
        query: &str,
        filter: &PostFilter,
    ) -> Result<i64> {
        let filter_json = serde_json::to_string(filter)?;
        self.conn.execute(
            "INSERT INTO smart_albums(name, host, query, filter_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![name, host.slug(), query.trim(), filter_json, now_unix()],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn delete_smart_album(&self, id: i64) {
        let _ = self
            .conn
            .execute("DELETE FROM smart_albums WHERE id = ?1", params![id]);
    }

    // --- Tag Autocomplete Cache ---

    pub fn tag_count(&self, host: ImageSource) -> usize {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM tag_cache WHERE host = ?1",
                params![host.slug()],
                |row| row.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize
    }

    pub fn replace_tags(&mut self, host: ImageSource, tags: &[(String, u8)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM tag_cache WHERE host = ?1", params![host.slug()])?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO tag_cache(host, name, tag_type) VALUES (?1, ?2, ?3)",
            )?;
            for (name, ty) in tags {
                stmt.execute(params![host.slug(), name, *ty as i64])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Boundary-aware autocomplete (exact prefix -> `_prefix` word boundary -> substring).
    pub fn autocomplete_tags(
        &self,
        host: ImageSource,
        prefix: &str,
        limit: usize,
    ) -> Vec<TagSuggestion> {
        let p = prefix.trim().to_lowercase();
        if p.is_empty() {
            return Vec::new();
        }
        let escaped = p
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let like_sub = format!("%{escaped}%");
        let like_pre = format!("{escaped}%");
        let like_word = format!("%\\_{escaped}%");
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT name, tag_type FROM tag_cache
             WHERE host = ?1 AND name LIKE ?2 ESCAPE '\\'
             ORDER BY
               CASE
                 WHEN name LIKE ?3 ESCAPE '\\' THEN 0
                 WHEN name LIKE ?4 ESCAPE '\\' THEN 1
                 ELSE 2
               END,
               LENGTH(name) ASC
             LIMIT ?5",
        ) else {
            return Vec::new();
        };
        stmt.query_map(
            params![host.slug(), like_sub, like_pre, like_word, limit as i64],
            |row| {
                Ok(TagSuggestion {
                    name: row.get(0)?,
                    tag_type: row.get::<_, i64>(1)? as u8,
                })
            },
        )
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_post(id: u64, host: ImageSource) -> ImagePost {
        ImagePost {
            id,
            title: String::new(),
            tags: "sunset landscape".into(),
            rating: "s".into(),
            score: 10,
            width: 1920,
            height: 1080,
            sample_width: 0,
            sample_height: 0,
            jpeg_width: 0,
            jpeg_height: 0,
            source: String::new(),
            preview_url: "https://example.com/p.jpg".into(),
            sample_url: String::new(),
            jpeg_url: String::new(),
            file_url: String::new(),
            host,
        }
    }

    #[test]
    fn favorites_and_history_roundtrip() {
        let db = AppStorage::open_in_memory().unwrap();
        let p1 = test_post(101, ImageSource::Yandere);
        let p2 = test_post(202, ImageSource::Danbooru);

        assert!(db.toggle_favorite(&p1));
        assert_eq!(db.list_favorites().len(), 1);
        assert!(!db.toggle_favorite(&p1));
        assert!(db.list_favorites().is_empty());

        db.record_browse(&p1);
        db.record_browse(&p2);
        db.record_browse(&p1);
        let bh = db.list_browse_history(10);
        assert_eq!(bh.len(), 2);
        assert_eq!(bh[0].post.id, 101);

        db.record_search(ImageSource::Yandere, "sakura sunset");
        assert_eq!(db.list_search_history(10).len(), 1);
    }

    #[test]
    fn wallpaper_history_and_albums_and_tags() {
        let mut db = AppStorage::open_in_memory().unwrap();
        let id = db
            .record_wallpaper(&WallpaperHistoryItem {
                id: 0,
                applied_at: 100,
                title: "Coastal Overlook".into(),
                bg_color: None,
                bg_depth: None,
                fg_color: None,
                fg_depth: None,
                ai_color: None,
                ai_depth: None,
                thumb_path: None,
                params: RenderParams::default(),
            })
            .unwrap();
        assert!(id > 0);
        assert_eq!(db.list_wallpaper_history(10).len(), 1);

        let aid = db
            .create_smart_album("Sunset 4K", ImageSource::Konachan, "sunset", &PostFilter::default())
            .unwrap();
        assert!(aid > 0);
        assert_eq!(db.list_smart_albums().len(), 1);
        db.delete_smart_album(aid);
        assert!(db.list_smart_albums().is_empty());

        db.replace_tags(
            ImageSource::Yandere,
            &[
                ("sunset".into(), 0),
                ("golden_sunset".into(), 0),
                ("unsunset".into(), 0),
            ],
        )
        .unwrap();
        let matches = db.autocomplete_tags(ImageSource::Yandere, "sun", 5);
        assert_eq!(matches[0].name, "sunset");
        assert_eq!(matches[1].name, "golden_sunset");
    }
}
