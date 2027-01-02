//! Database selection persisted in the data directory.
//!
//! The console chooses a SQLite file inside the data directory or a
//! PostgreSQL/MySQL 8 server. The selected connection lives in a private,
//! atomically replaced file; a transition record tracks an in-flight switch so
//! a restarted process can report progress without exposing credentials.
//!
//! Everything here is read-only towards the target database unless the caller
//! explicitly saves configuration: preflight inspects schema, migration
//! checksums, keystore continuity, privileges and the instance lock through a
//! raw connection, never runs migrations and never writes a keystore marker.

use crate::database::{DatabaseKind, install_drivers};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::Digest;
use sqlx::{Connection, Row};
use sqlx_core::any::AnyConnection;
use std::{
    collections::HashSet,
    path::{Component, Path, PathBuf},
    sync::LazyLock,
    time::Duration,
};

const CONFIG_FILE: &str = "database-config.json";
const TRANSITION_FILE: &str = "database-transition.json";
const DEFAULT_SQLITE_FILE: &str = "sepia.db";
const DATABASE_URL_ENV: &str = "SEPIA_DATABASE_URL";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const INSPECT_TIMEOUT: Duration = Duration::from_secs(20);
const MESSAGE_LIMIT: usize = 240;

/// Application tables that a Sepia schema may contain. Derived from the
/// migration series; `_sqlx_migrations`, `sepia_write_lock` and
/// `keystore_metadata` are bookkeeping and checked separately.
static KNOWN_TABLES: LazyLock<HashSet<String>> = LazyLock::new(|| {
    static CREATE_TABLE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?i)CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`]?([A-Za-z_][A-Za-z0-9_]*)"#,
        )
        .expect("table name pattern")
    });
    let mut known: HashSet<String> = BOOKKEEPING_TABLES
        .iter()
        .map(|table| (*table).to_string())
        .collect();
    for migrator in [
        &crate::MIGRATIONS,
        &crate::POSTGRES_MIGRATIONS,
        &crate::MYSQL_MIGRATIONS,
    ] {
        for migration in migrator.migrations.iter() {
            for capture in CREATE_TABLE.captures_iter(migration.sql.as_ref()) {
                known.insert(capture[1].to_ascii_lowercase());
            }
        }
    }
    known
});
const BOOKKEEPING_TABLES: &[&str] = &["_sqlx_migrations", "sepia_write_lock", "keystore_metadata"];

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatabaseConfig {
    pub kind: DatabaseKind,
    pub url: String,
}

impl std::fmt::Debug for DatabaseConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DatabaseConfig")
            .field("kind", &self.kind)
            .field("url", &"<redacted>")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionPhase {
    Prepared,
    Draining,
    Migrating,
    Restarting,
    Starting,
    Complete,
    Failed,
    FailedStopped,
}

impl TransitionPhase {
    /// A record that still owns the switch. `Prepared` may be superseded
    /// because that phase has not frozen any writes yet.
    fn blocks_new_transition(self) -> bool {
        matches!(
            self,
            Self::Draining | Self::Migrating | Self::Restarting | Self::Starting
        )
    }
}

/// Private transition record. `previous`/`target` hold connection URLs and
/// therefore only live in the 0600/restricted-ACL transition file; the public
/// [`TransitionStatus`] never carries them.
#[derive(Clone, Serialize, Deserialize)]
pub struct TransitionState {
    pub id: String,
    pub phase: TransitionPhase,
    pub message: String,
    pub started_at: i64,
    pub updated_at: i64,
    pub attempt: u8,
    pub mode: String,
    pub previous: DatabaseConfig,
    pub target: DatabaseConfig,
    pub rollback_attempted: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TransitionStatus {
    pub id: String,
    pub phase: TransitionPhase,
    pub message: String,
    pub started_at: i64,
    pub updated_at: i64,
    pub attempt: u8,
    pub mode: String,
    pub rollback_attempted: bool,
}

impl std::fmt::Debug for TransitionState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TransitionState")
            .field("id", &self.id)
            .field("phase", &self.phase)
            .field("message", &sanitize_message(&self.message))
            .field("started_at", &self.started_at)
            .field("updated_at", &self.updated_at)
            .field("attempt", &self.attempt)
            .field("mode", &self.mode)
            .field("previous", &self.previous)
            .field("target", &self.target)
            .field("rollback_attempted", &self.rollback_attempted)
            .finish()
    }
}

impl std::fmt::Debug for TransitionStatus {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TransitionStatus")
            .field("id", &self.id)
            .field("phase", &self.phase)
            .field("message", &sanitize_message(&self.message))
            .field("started_at", &self.started_at)
            .field("updated_at", &self.updated_at)
            .field("attempt", &self.attempt)
            .field("mode", &self.mode)
            .field("rollback_attempted", &self.rollback_attempted)
            .finish()
    }
}

impl From<&TransitionState> for TransitionStatus {
    fn from(state: &TransitionState) -> Self {
        Self {
            id: state.id.clone(),
            phase: state.phase,
            message: sanitize_message(&state.message),
            started_at: state.started_at,
            updated_at: state.updated_at,
            attempt: state.attempt,
            mode: state.mode.clone(),
            rollback_attempted: state.rollback_attempted,
        }
    }
}

/// Result of a full, read-only switch preflight. Contains no connection URLs,
/// usernames, hosts or secrets; `target_id` is an opaque digest.
#[derive(Debug, Clone, Serialize)]
pub struct Preflight {
    pub target_id: String,
    pub kind: DatabaseKind,
    pub mode: String,
    pub initialized: bool,
    pub empty: bool,
    pub needs_bootstrap: bool,
    pub migration_supported: bool,
    pub marker_present: bool,
    pub master_key_compatible: Option<bool>,
    pub admin_available: bool,
}

pub fn config_path(directory: &Path) -> PathBuf {
    directory.join(CONFIG_FILE)
}

pub fn transition_path(directory: &Path) -> PathBuf {
    directory.join(TRANSITION_FILE)
}

pub fn load_config(directory: &Path) -> Result<Option<DatabaseConfig>, String> {
    let path = config_path(directory);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err("database configuration file could not be read".into()),
    };
    let config: DatabaseConfig = serde_json::from_slice(&bytes)
        .map_err(|_| "database configuration file is invalid".to_string())?;
    // The file may hold a restored environment configuration, including an
    // absolute SQLite URL. UI writes still pass through `validate_config`.
    validate_effective_config(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database configuration does not match the selected backend".into());
    }
    Ok(Some(config))
}

/// The authoritative connection shared by startup and the console: an
/// explicit console selection first, then the deployment environment for
/// installations that never used the console, then the default SQLite file.
/// The second value names the source (`configured`, `environment`, `default`).
/// A blank `SEPIA_DATABASE_URL` counts as unset, so both paths agree.
pub fn effective_config(directory: &Path) -> Result<(DatabaseConfig, &'static str), String> {
    if let Some(config) = load_config(directory)? {
        return Ok((config, "configured"));
    }
    if let Some(url) = non_blank_environment_url()? {
        validate_effective_config(&url)?;
        let kind = DatabaseKind::from_url(&url)?;
        return Ok((DatabaseConfig { kind, url }, "environment"));
    }
    Ok((sqlite_config(DEFAULT_SQLITE_FILE)?, "default"))
}

/// Returns the deployment database URL only when the environment variable has
/// a non-blank value. All callers use this helper so an empty variable has the
/// same meaning as an unset variable.
pub fn non_blank_environment_url() -> Result<Option<String>, String> {
    let Some(value) = std::env::var_os(DATABASE_URL_ENV) else {
        return Ok(None);
    };
    let url = value
        .into_string()
        .map_err(|_| format!("{DATABASE_URL_ENV} is not valid UTF-8"))?;
    Ok((!url.trim().is_empty()).then_some(url))
}

/// Strict UI validation: a SQLite target is exactly one plain filename inside
/// the data directory. Absolute paths, subdirectories, traversal, encoded
/// characters, drive prefixes, query strings and symlinks are rejected by the
/// save/preflight entry points.
pub fn validate_config(kind: &DatabaseKind, url: &str) -> Result<(), String> {
    validate_basic_url(url)?;
    let parsed = DatabaseKind::from_url(url).map_err(|_| "unsupported database URL".to_string())?;
    if parsed != *kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    match kind {
        DatabaseKind::Sqlite => {
            if url.contains(['%', '?', '#']) {
                return Err(
                    "SQLite database must be a simple filename inside the data directory".into(),
                );
            }
            let location = parse_sqlite_url(url, false)?;
            let SqliteLocation::Relative(path) = location else {
                return Err("SQLite database must be a filename inside the data directory".into());
            };
            let mut components = path.components();
            let Some(Component::Normal(name)) = components.next() else {
                return Err("SQLite database must be a filename inside the data directory".into());
            };
            if components.next().is_some() {
                return Err("SQLite database must be a filename inside the data directory".into());
            }
            validate_sqlite_filename(&name.to_string_lossy())?;
        }
        DatabaseKind::Postgres | DatabaseKind::MySql => {
            let remainder = url
                .split_once("://")
                .map(|(_, remainder)| remainder)
                .unwrap_or_default();
            if remainder.trim().is_empty() {
                return Err("database URL is incomplete".into());
            }
        }
    }
    Ok(())
}

/// Environment-provided URLs are operator-controlled, so an absolute SQLite
/// path is allowed there. UI saves still go through [`validate_config`].
fn validate_effective_config(url: &str) -> Result<(), String> {
    validate_basic_url(url)?;
    let kind = DatabaseKind::from_url(url)?;
    if kind == DatabaseKind::Sqlite {
        let _ = parse_sqlite_url(url, true)?;
    }
    Ok(())
}

fn validate_basic_url(url: &str) -> Result<(), String> {
    if url.trim().is_empty() || url.trim() != url || url.chars().any(char::is_control) {
        return Err("database URL is empty or malformed".into());
    }
    if url.chars().any(char::is_whitespace) {
        return Err("database URL must not contain whitespace".into());
    }
    Ok(())
}

fn validate_sqlite_filename(name: &str) -> Result<(), String> {
    let invalid = name.is_empty()
        || name == "."
        || name == ".."
        || name.chars().any(char::is_whitespace)
        || name.chars().any(char::is_control)
        || name.contains(['/', '\\', '%', ':', '?', '#', '*', '"', '<', '>', '|'])
        || name.ends_with('.')
        || name.ends_with(' ');
    if invalid {
        return Err("SQLite database must be a simple filename inside the data directory".into());
    }
    let stem = name
        .split_once('.')
        .map(|(stem, _)| stem)
        .unwrap_or(name)
        .to_ascii_uppercase();
    const RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if RESERVED.contains(&stem.as_str()) {
        return Err("SQLite database filename is reserved by the operating system".into());
    }
    Ok(())
}

enum SqliteLocation {
    Relative(PathBuf),
    Absolute(PathBuf),
}

fn parse_sqlite_url(url: &str, allow_absolute: bool) -> Result<SqliteLocation, String> {
    let remainder = url
        .strip_prefix("sqlite://")
        .ok_or_else(|| "invalid SQLite URL".to_string())?;
    if remainder.is_empty() {
        return Err("SQLite database path is empty".into());
    }
    // Query parameters are never part of the UI form; an environment URL may
    // carry them. They are replaced by the mode this module needs.
    let path_part = remainder
        .split_once('?')
        .map(|(path, _)| path)
        .unwrap_or(remainder);
    if path_part.is_empty() || path_part.chars().any(char::is_control) {
        return Err("invalid SQLite database path".into());
    }
    let decoded = percent_encoding::percent_decode_str(path_part)
        .decode_utf8()
        .map_err(|_| "invalid SQLite database path".to_string())?;
    let decoded = decoded.as_ref();
    if decoded.contains('\0') || decoded.chars().any(char::is_control) {
        return Err("invalid SQLite database path".into());
    }
    let is_absolute =
        decoded.starts_with('/') || decoded.starts_with('\\') || looks_windows_absolute(decoded);
    if is_absolute {
        if !allow_absolute {
            return Err("SQLite database must be a filename inside the data directory".into());
        }
        let path = PathBuf::from(decoded);
        #[cfg(windows)]
        let path = {
            // `sqlite:///C:/...` decodes to `/C:/...`; the filesystem uses
            // `C:/...`. Unix keeps its leading slash.
            let text = path.to_string_lossy();
            let trimmed = text.trim_start_matches('/');
            if looks_windows_absolute(trimmed) {
                PathBuf::from(trimmed)
            } else {
                path
            }
        };
        return Ok(SqliteLocation::Absolute(path));
    }
    let path = PathBuf::from(decoded);
    if !path
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err("SQLite database path must not contain traversal".into());
    }
    Ok(SqliteLocation::Relative(path))
}

fn looks_windows_absolute(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\')
}

/// Preflight also runs on the environment-provided connection at startup, so
/// an absolute SQLite path is accepted there; relative paths are still
/// confined to the data directory.
fn ensure_preflight_sqlite_target(directory: &Path, config: &DatabaseConfig) -> Result<(), String> {
    if config.kind != DatabaseKind::Sqlite {
        return Ok(());
    }
    match parse_sqlite_url(&config.url, true)? {
        SqliteLocation::Absolute(_) => Ok(()),
        SqliteLocation::Relative(_) => ensure_sqlite_inside_directory(directory, config),
    }
}

fn sqlite_path_from_location(location: SqliteLocation) -> PathBuf {
    match location {
        SqliteLocation::Relative(path) | SqliteLocation::Absolute(path) => path,
    }
}

/// Filesystem path encoded by a SQLite URL (absolute stays absolute).
pub fn sqlite_path(url: &str) -> Result<PathBuf, String> {
    parse_sqlite_url(url, true).map(sqlite_path_from_location)
}

/// Rejects a SQLite filename that resolves outside the data directory,
/// including through an existing symlink.
pub fn ensure_sqlite_inside_directory(
    directory: &Path,
    config: &DatabaseConfig,
) -> Result<(), String> {
    if config.kind != DatabaseKind::Sqlite {
        return Ok(());
    }
    let SqliteLocation::Relative(relative) = parse_sqlite_url(&config.url, false)? else {
        return Err("SQLite database must be a filename inside the data directory".into());
    };
    let mut components = relative.components();
    let Some(Component::Normal(name)) = components.next() else {
        return Err("SQLite database must be a filename inside the data directory".into());
    };
    if components.next().is_some() {
        return Err("SQLite database must be a filename inside the data directory".into());
    }
    validate_sqlite_filename(&name.to_string_lossy())?;
    let base = directory
        .canonicalize()
        .map_err(|_| "data directory is unavailable".to_string())?;
    let target = directory.join(name);
    if std::fs::symlink_metadata(&target).is_ok() {
        let resolved = target
            .canonicalize()
            .map_err(|_| "SQLite database path could not be resolved".to_string())?;
        if !resolved.starts_with(&base) {
            return Err("SQLite database must stay inside the data directory".into());
        }
        if !resolved.is_file() {
            return Err("SQLite database path is not a regular file".into());
        }
    }
    Ok(())
}

pub fn sqlite_config(filename: &str) -> Result<DatabaseConfig, String> {
    validate_sqlite_filename(filename)?;
    Ok(DatabaseConfig {
        kind: DatabaseKind::Sqlite,
        url: format!("sqlite://{filename}"),
    })
}

/// Resolves a configuration to the URL handed to sqlx. SQLite relative names
/// become absolute URLs under `directory`; absolute paths coming from the
/// environment are preserved.
pub fn resolve_url(config: &DatabaseConfig, directory: &Path) -> Result<String, String> {
    validate_basic_url(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    if config.kind != DatabaseKind::Sqlite {
        return Ok(config.url.clone());
    }
    let location = parse_sqlite_url(&config.url, true)?;
    let path = match location {
        SqliteLocation::Absolute(path) => path,
        SqliteLocation::Relative(path) => directory.join(path),
    };
    Ok(sqlite_url(&path, "rwc"))
}

fn sqlite_url(path: &Path, mode: &str) -> String {
    const ENCODE: &percent_encoding::AsciiSet = &percent_encoding::CONTROLS
        .add(b' ')
        .add(b'"')
        .add(b'#')
        .add(b'\'')
        .add(b'%')
        .add(b'<')
        .add(b'>')
        .add(b'?')
        .add(b'`')
        .add(b'{')
        .add(b'}')
        .add(b'|');
    let slash = path.to_string_lossy().replace('\\', "/");
    let encoded = percent_encoding::utf8_percent_encode(&slash, ENCODE).to_string();
    #[cfg(windows)]
    let encoded = {
        let trimmed = encoded.trim_start_matches('/');
        if looks_windows_absolute(trimmed) {
            trimmed.to_string()
        } else {
            encoded
        }
    };
    #[cfg(windows)]
    let prefix = "sqlite:///";
    #[cfg(not(windows))]
    let prefix = "sqlite://";
    format!("{prefix}{encoded}?mode={mode}")
}

/// Opaque, stable target identity. Never a schema hash: two different
/// databases must not collide merely because they share table names.
fn remote_target_id(config: &DatabaseConfig) -> Result<String, String> {
    let identity = {
        let parsed =
            url::Url::parse(&config.url).map_err(|_| "database URL is malformed".to_string())?;
        let host = parsed.host_str().unwrap_or("local").to_ascii_lowercase();
        let port = parsed
            .port()
            .unwrap_or(if config.kind == DatabaseKind::Postgres {
                5432
            } else {
                3306
            });
        let database = parsed.path().trim_matches('/');
        format!("{host}|{port}|{database}|{:?}", config.kind)
    };
    let digest = sha2::Sha256::digest(identity.as_bytes());
    Ok(hex::encode(digest)[..24].to_string())
}

pub fn target_id(config: &DatabaseConfig, directory: &Path) -> Result<String, String> {
    let identity = match config.kind {
        DatabaseKind::Sqlite => {
            let location = parse_sqlite_url(&config.url, true)?;
            let path = match location {
                SqliteLocation::Absolute(path) => path,
                SqliteLocation::Relative(path) => directory.join(path),
            };
            let normalized = std::fs::canonicalize(&path)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            #[cfg(windows)]
            let normalized = normalized.to_ascii_lowercase();
            format!("sqlite|{normalized}")
        }
        DatabaseKind::Postgres | DatabaseKind::MySql => return remote_target_id(config),
    };
    let digest = sha2::Sha256::digest(identity.as_bytes());
    Ok(hex::encode(digest)[..24].to_string())
}

// ---------------------------------------------------------------------------
// Read-only inspection
// ---------------------------------------------------------------------------

struct Inspection {
    kind: DatabaseKind,
    target_id: String,
    app_tables: usize,
    empty: bool,
    marker_table_exists: bool,
    marker_present: bool,
    initialized: bool,
    marker: Option<(String, String)>,
}

impl Inspection {
    fn target_state(&self) -> &'static str {
        if self.empty {
            "empty"
        } else if !self.marker_present {
            "schema_without_key_marker"
        } else if self.initialized {
            "initialized"
        } else {
            "pending_bootstrap"
        }
    }

    fn state_without_urls(&self) -> serde_json::Value {
        serde_json::json!({
            "database_kind": kind_name(self.kind),
            "target_state": self.target_state(),
            "initialized": self.initialized,
            "empty": self.empty,
            "needs_bootstrap": !self.initialized && (self.empty || self.marker_present),
            "keystore_marker": self.marker_present,
            "marker_table_exists": self.marker_table_exists,
            "application_tables": self.app_tables,
            "target_id": self.target_id,
            "migration_supported": self.kind == DatabaseKind::Postgres,
        })
    }
}

/// Read-only connection test used by the console. Runs no migrations and
/// writes no keystore marker; a missing SQLite file is reported as empty but
/// is not created.
pub async fn test_connection(
    config: &DatabaseConfig,
    directory: &Path,
) -> Result<serde_json::Value, String> {
    validate_config(&config.kind, &config.url)?;
    ensure_sqlite_inside_directory(directory, config)?;
    probe_data_directory(directory)?;
    let inspection = inspect_target(config, directory).await?;
    Ok(inspection.state_without_urls())
}

/// Keystore continuity wrapper for the console. Returns `false` when the
/// target has no marker (including a missing SQLite file), and an error when a
/// marker exists but the current master key cannot decrypt it.
pub async fn verify_existing_keystore(
    config: &DatabaseConfig,
    directory: &Path,
    keys: &crate::KeyStore,
) -> Result<bool, String> {
    // Startup verifies the effective configuration, which may come from the
    // trusted environment and use an absolute SQLite path.
    validate_basic_url(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    ensure_preflight_sqlite_target(directory, config)?;
    let inspection = inspect_target(config, directory).await?;
    if !inspection.marker_table_exists {
        return Ok(false);
    }
    let Some((nonce, ciphertext)) = inspection.marker else {
        return Err("database keystore marker is missing".into());
    };
    match keys.decrypt(&nonce, &ciphertext) {
        Ok(value) if &*value == "sepia-key-check-v1" => Ok(true),
        _ => Err("master key cannot decrypt existing database credentials".into()),
    }
}

/// Full switch/startup preflight. `mode` is `connect` (attach to an existing
/// or empty database, bootstrapping it if needed) or `migrate` (SQLite ->
/// empty PostgreSQL). The target is only inspected: no schema, migration,
/// marker or lock state is written to it.
pub async fn preflight(
    config: &DatabaseConfig,
    directory: &Path,
    keys: &crate::KeyStore,
    mode: &str,
) -> Result<Preflight, String> {
    validate_basic_url(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    if !matches!(mode, "connect" | "migrate") {
        return Err("database switch mode must be connect or migrate".into());
    }
    if mode == "migrate" && config.kind != DatabaseKind::Postgres {
        return Err("migration is only supported from SQLite to PostgreSQL".into());
    }
    probe_data_directory(directory)?;

    let target_id = target_id(config, directory)?;
    let inspection = if config.kind == DatabaseKind::Sqlite {
        ensure_preflight_sqlite_target(directory, config)?;
        inspect_target(config, directory).await?
    } else {
        inspect_remote_with_gates(config).await?
    };

    if inspection.kind != config.kind {
        return Err("database backend changed during preflight".into());
    }
    if mode == "migrate" {
        if !inspection.empty {
            return Err("migration target database must be empty".into());
        }
    } else {
        if inspection.app_tables > 0 && !inspection.marker_present {
            return Err(
                "target database has an application schema but no Sepia keystore marker".into(),
            );
        }
        if let Some((nonce, ciphertext)) = &inspection.marker {
            match keys.decrypt(nonce, ciphertext) {
                Ok(value) if &*value == "sepia-key-check-v1" => {}
                _ => return Err("master key cannot decrypt existing database credentials".into()),
            }
        }
    }

    Ok(Preflight {
        target_id,
        kind: config.kind,
        mode: mode.into(),
        initialized: inspection.initialized,
        empty: inspection.empty,
        needs_bootstrap: mode == "connect" && !inspection.initialized,
        migration_supported: config.kind == DatabaseKind::Postgres,
        marker_present: inspection.marker_present,
        master_key_compatible: inspection.marker.as_ref().map(|(nonce, ciphertext)| {
            matches!(
                keys.decrypt(nonce, ciphertext),
                Ok(value) if &*value == "sepia-key-check-v1"
            )
        }),
        admin_available: inspection.initialized,
    })
}

async fn inspect_target(config: &DatabaseConfig, directory: &Path) -> Result<Inspection, String> {
    install_drivers();
    let target_id = target_id(config, directory)?;
    if config.kind == DatabaseKind::Sqlite {
        let location = parse_sqlite_url(&config.url, true)?;
        let path = match location {
            SqliteLocation::Absolute(path) => path,
            SqliteLocation::Relative(path) => directory.join(path),
        };
        if !path.exists() {
            return Ok(Inspection {
                kind: config.kind,
                target_id,
                app_tables: 0,
                empty: true,
                marker_table_exists: false,
                marker_present: false,
                initialized: false,
                marker: None,
            });
        }
        if !path.is_file() {
            return Err("SQLite database path is not a regular file".into());
        }
        let metadata = std::fs::metadata(&path)
            .map_err(|_| "SQLite database file is unavailable".to_string())?;
        if metadata.permissions().readonly() {
            return Err("SQLite database file is read-only".into());
        }
        if metadata.len() > 0 {
            use std::io::Read;
            let mut header = [0u8; 16];
            std::fs::File::open(&path)
                .and_then(|mut file| file.read_exact(&mut header))
                .map_err(|_| "SQLite database file is unreadable".to_string())?;
            if &header != b"SQLite format 3\0" {
                return Err("SQLite database file is not a valid SQLite database".into());
            }
        }
        let url = sqlite_url(&path, "ro");
        let mut connection = bounded_connect(&url).await?;
        let result = read_inspection(&mut connection, config.kind, target_id).await;
        let close = connection.close().await;
        return match (result, close) {
            (Ok(inspection), Ok(())) => Ok(inspection),
            (Ok(_), Err(_)) => Err("database connection could not be closed".into()),
            (Err(message), _) => Err(message),
        };
    }
    let mut connection = bounded_connect(&config.url).await?;
    let result = read_inspection(&mut connection, config.kind, target_id).await;
    let close = connection.close().await;
    match (result, close) {
        (Ok(inspection), Ok(())) => Ok(inspection),
        (Ok(_), Err(_)) => Err("database connection could not be closed".into()),
        (Err(message), _) => Err(message),
    }
}

async fn inspect_remote_with_gates(config: &DatabaseConfig) -> Result<Inspection, String> {
    install_drivers();
    let target_id = remote_target_id(config)?;
    let mut connection = bounded_connect(&config.url).await?;
    let result = tokio::time::timeout(INSPECT_TIMEOUT, async {
        let inspection = read_inspection(&mut connection, config.kind, target_id).await?;
        check_privileges(&mut connection, config.kind, inspection.app_tables).await?;
        acquire_temporary_lock(&mut connection, config.kind).await?;
        release_temporary_lock(&mut connection, config.kind).await?;
        Ok::<Inspection, String>(inspection)
    })
    .await
    .map_err(|_| "database connection timed out".to_string())?;
    let close = connection.close().await;
    match (result, close) {
        (Ok(inspection), Ok(())) => Ok(inspection),
        (Ok(_), Err(_)) => Err("database connection could not be closed".into()),
        (Err(message), _) => Err(message),
    }
}

async fn bounded_connect(url: &str) -> Result<AnyConnection, String> {
    tokio::time::timeout(CONNECT_TIMEOUT, AnyConnection::connect(url))
        .await
        .map_err(|_| "database connection timed out".to_string())?
        .map_err(|error| sanitize_error(&error.to_string()))
}

async fn read_inspection(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
    target_id: String,
) -> Result<Inspection, String> {
    tokio::time::timeout(
        INSPECT_TIMEOUT,
        read_inspection_bounded(connection, kind, target_id),
    )
    .await
    .map_err(|_| "database connection timed out".to_string())?
}

async fn read_inspection_bounded(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
    target_id: String,
) -> Result<Inspection, String> {
    let mut tables = fetch_tables(connection, kind).await?;
    tables.sort();
    tables.dedup();
    let known = &*KNOWN_TABLES;
    if let Some(unknown) = tables.iter().find(|table| !known.contains(table.as_str())) {
        let _ = unknown;
        return Err("target database contains a schema that Sepia did not create".into());
    }
    let app_tables = tables
        .iter()
        .filter(|table| !BOOKKEEPING_TABLES.contains(&table.as_str()))
        .count();
    if !tables.is_empty() && app_tables == 0 {
        return Err("target database contains an incomplete Sepia schema".into());
    }
    if tables.iter().any(|table| table == "_sqlx_migrations") {
        check_migrations(connection, kind, app_tables).await?;
    } else if app_tables > 0 {
        return Err("target database schema is not compatible with this Sepia version".into());
    }

    let marker_table_exists = tables.iter().any(|table| table == "keystore_metadata");
    let marker = if marker_table_exists {
        let row = sqlx::query("SELECT nonce, ciphertext FROM keystore_metadata WHERE id = 1")
            .fetch_optional(&mut *connection)
            .await
            .map_err(|_| "database keystore marker query failed".to_string())?;
        match row {
            Some(row) => {
                let row = crate::database::normalize_row(row, kind)
                    .map_err(|_| "database keystore marker is invalid".to_string())?;
                let nonce = row
                    .try_get::<String, _>("nonce")
                    .map_err(|_| "database keystore marker is invalid".to_string())?;
                let ciphertext = row
                    .try_get::<String, _>("ciphertext")
                    .map_err(|_| "database keystore marker is invalid".to_string())?;
                Some((nonce, ciphertext))
            }
            None => None,
        }
    } else {
        None
    };
    let initialized = if tables.iter().any(|table| table == "admins") {
        sqlx::query("SELECT 1 FROM admins LIMIT 1")
            .fetch_optional(&mut *connection)
            .await
            .map_err(|_| "database administrator state query failed".to_string())?
            .is_some()
    } else {
        false
    };
    Ok(Inspection {
        kind,
        target_id,
        empty: tables.is_empty(),
        app_tables,
        marker_table_exists,
        marker_present: marker.is_some(),
        initialized,
        marker,
    })
}

async fn fetch_tables(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
) -> Result<Vec<String>, String> {
    let statement = match kind {
        DatabaseKind::Sqlite => {
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        }
        DatabaseKind::Postgres => {
            "SELECT table_name::text AS name FROM information_schema.tables WHERE table_schema = current_schema() AND table_type = 'BASE TABLE' ORDER BY table_name"
        }
        DatabaseKind::MySql => {
            "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = DATABASE() AND table_type = 'BASE TABLE' ORDER BY table_name"
        }
    };
    let rows = sqlx::query(statement)
        .fetch_all(&mut *connection)
        .await
        .map_err(|_| "database table inventory query failed".to_string())?;
    rows.into_iter()
        .map(|row| {
            row.try_get::<String, _>("name")
                .map_err(|_| "database schema could not be read".to_string())
        })
        .collect()
}

async fn check_migrations(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
    app_tables: usize,
) -> Result<(), String> {
    let statement = match kind {
        DatabaseKind::Sqlite => {
            "SELECT version, CASE WHEN success THEN 1 ELSE 0 END AS success, hex(checksum) AS checksum FROM _sqlx_migrations ORDER BY version"
        }
        DatabaseKind::Postgres => {
            "SELECT version, CASE WHEN success THEN 1 ELSE 0 END AS success, encode(checksum, 'hex') AS checksum FROM _sqlx_migrations ORDER BY version"
        }
        DatabaseKind::MySql => {
            "SELECT version, CASE WHEN success THEN 1 ELSE 0 END AS success, CAST(HEX(checksum) AS CHAR) AS checksum FROM _sqlx_migrations ORDER BY version"
        }
    };
    let rows = sqlx::query(statement)
        .fetch_all(&mut *connection)
        .await
        .map_err(|_| "database migration metadata query failed".to_string())?;
    if rows.is_empty() && app_tables > 0 {
        return Err("target database schema is not compatible with this Sepia version".into());
    }
    let migrator = migrator(kind);
    for row in &rows {
        let row = crate::database::normalize_row(row.clone(), kind)
            .map_err(|_| "database migration metadata is invalid".to_string())?;
        let version = row
            .try_get::<i64, _>("version")
            .map_err(|_| "database migration version is invalid".to_string())?;
        let success = row
            .try_get::<i32, _>("success")
            .map_err(|_| "database migration success flag is invalid".to_string())?;
        let checksum = row
            .try_get::<String, _>("checksum")
            .map_err(|_| "database migration checksum is invalid".to_string())?;
        let migration = migrator
            .migrations
            .iter()
            .find(|migration| migration.version == version)
            .ok_or_else(|| "target database schema is newer than this Sepia version".to_string())?;
        if success != 1 {
            return Err("target database has a failed migration".into());
        }
        if checksum.to_ascii_lowercase() != hex::encode(migration.checksum.as_ref()) {
            return Err("target database migrations do not match this Sepia version".into());
        }
    }
    Ok(())
}

fn migrator(kind: DatabaseKind) -> &'static sqlx::migrate::Migrator {
    match kind {
        DatabaseKind::Sqlite => &crate::MIGRATIONS,
        DatabaseKind::Postgres => &crate::POSTGRES_MIGRATIONS,
        DatabaseKind::MySql => &crate::MYSQL_MIGRATIONS,
    }
}

async fn check_privileges(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
    app_tables: usize,
) -> Result<(), String> {
    let mut required: Vec<&str> = vec!["CREATE"];
    if app_tables > 0 {
        required.extend(["SELECT", "INSERT", "UPDATE", "DELETE"]);
    }
    match kind {
        DatabaseKind::Sqlite => Ok(()),
        DatabaseKind::Postgres => {
            let row = sqlx::query(
                "SELECT CASE WHEN has_schema_privilege(current_user, current_schema(), 'USAGE') THEN 1 ELSE 0 END AS usage_ok, \
                        CASE WHEN has_schema_privilege(current_user, current_schema(), 'CREATE') THEN 1 ELSE 0 END AS create_ok",
            )
            .fetch_one(&mut *connection)
            .await
            .map_err(|_| "database privilege metadata could not be read".to_string())?;
            let usage = row.try_get::<i64, _>("usage_ok").unwrap_or(0) == 1;
            let create = row.try_get::<i64, _>("create_ok").unwrap_or(0) == 1;
            let mut missing = Vec::new();
            if !usage {
                missing.push("USAGE");
            }
            if !create {
                missing.push("CREATE");
            }
            if app_tables > 0 {
                let missing_tables = sqlx::query(
                    "SELECT COUNT(*) AS missing FROM information_schema.tables t \
                     WHERE t.table_schema = current_schema() AND t.table_type = 'BASE TABLE' \
                       AND NOT (has_table_privilege(current_user, format('%I.%I', t.table_schema, t.table_name), 'SELECT') \
                                AND has_table_privilege(current_user, format('%I.%I', t.table_schema, t.table_name), 'INSERT') \
                                AND has_table_privilege(current_user, format('%I.%I', t.table_schema, t.table_name), 'UPDATE') \
                                AND has_table_privilege(current_user, format('%I.%I', t.table_schema, t.table_name), 'DELETE'))",
                )
                .fetch_one(&mut *connection)
                .await
                .map_err(|_| "database privilege metadata could not be read".to_string())?
                .try_get::<i64, _>("missing")
                .unwrap_or(0);
                if missing_tables > 0 {
                    missing.extend(["SELECT", "INSERT", "UPDATE", "DELETE"]);
                }
            }
            if missing.is_empty() {
                Ok(())
            } else {
                missing.sort();
                missing.dedup();
                Err(format!(
                    "database account lacks required privileges: {}",
                    missing.join(", ")
                ))
            }
        }
        DatabaseKind::MySql => {
            let rows = sqlx::query(
                "SELECT PRIVILEGE_TYPE AS privilege_type FROM information_schema.USER_PRIVILEGES \
                   WHERE GRANTEE = CONCAT(QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', 1)), '@', QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', -1))) \
                 UNION \
                 SELECT PRIVILEGE_TYPE FROM information_schema.SCHEMA_PRIVILEGES \
                   WHERE TABLE_SCHEMA = DATABASE() AND GRANTEE = CONCAT(QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', 1)), '@', QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', -1))) \
                 UNION \
                 SELECT PRIVILEGE_TYPE FROM information_schema.TABLE_PRIVILEGES \
                   WHERE TABLE_SCHEMA = DATABASE() AND GRANTEE = CONCAT(QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', 1)), '@', QUOTE(SUBSTRING_INDEX(CURRENT_USER(), '@', -1)))",
            )
            .fetch_all(&mut *connection)
            .await
            .map_err(|_| "database privilege metadata could not be read".to_string())?;
            let mut granted = HashSet::new();
            for row in rows {
                if let Ok(privilege) = row.try_get::<String, _>("privilege_type") {
                    granted.insert(privilege.to_ascii_uppercase());
                }
            }
            let all = granted.contains("ALL PRIVILEGES") || granted.contains("ALL");
            let missing: Vec<&str> = required
                .iter()
                .copied()
                .filter(|privilege| !all && !granted.contains(*privilege))
                .collect();
            if missing.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "database account lacks required privileges: {}",
                    missing.join(", ")
                ))
            }
        }
    }
}

async fn acquire_temporary_lock(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
) -> Result<(), String> {
    let acquired = match kind {
        DatabaseKind::Sqlite => return Ok(()),
        DatabaseKind::Postgres => {
            // Same database-scoped key as the instance lock in database.rs:
            // advisory locks span the whole cluster (#385).
            sqlx::query_scalar::<_, i64>("SELECT (pg_try_advisory_lock((SELECT (oid::bigint << 32) | 7365704261 FROM pg_database WHERE datname = current_database())))::int")
                .fetch_one(&mut *connection)
                .await
                .map_err(|error| sanitize_error(&error.to_string()))?
                == 1
        }
        DatabaseKind::MySql => {
            sqlx::query_scalar::<_, i64>(
                "SELECT GET_LOCK(CONCAT('sepia:', SHA2(DATABASE(), 224)), 0)",
            )
            .fetch_one(&mut *connection)
            .await
            .map_err(|error| sanitize_error(&error.to_string()))?
                == 1
        }
    };
    if !acquired {
        return Err("another gateway is already using the target database".into());
    }
    Ok(())
}

async fn release_temporary_lock(
    connection: &mut AnyConnection,
    kind: DatabaseKind,
) -> Result<(), String> {
    let released = match kind {
        DatabaseKind::Sqlite => return Ok(()),
        DatabaseKind::Postgres => {
            sqlx::query_scalar::<_, i64>("SELECT (pg_advisory_unlock((SELECT (oid::bigint << 32) | 7365704261 FROM pg_database WHERE datname = current_database())))::int")
                .fetch_one(&mut *connection)
                .await
                .map_err(|error| sanitize_error(&error.to_string()))?
                == 1
        }
        DatabaseKind::MySql => {
            sqlx::query_scalar::<_, i64>(
                "SELECT IFNULL(RELEASE_LOCK(CONCAT('sepia:', SHA2(DATABASE(), 224))), 0)",
            )
            .fetch_one(&mut *connection)
            .await
            .map_err(|error| sanitize_error(&error.to_string()))?
                == 1
        }
    };
    if !released {
        return Err("target database instance lock could not be released".into());
    }
    Ok(())
}

/// Advisory lock held outside `Store::connect_url`, so a switch can prove the
/// target is unused before running migrations. Dropping the guard stops the
/// keepalive and closes the session, releasing the lock.
pub struct DatabaseLock {
    task: tokio::task::JoinHandle<()>,
    lost: tokio::sync::watch::Receiver<bool>,
}

impl Drop for DatabaseLock {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl DatabaseLock {
    pub async fn wait_lost(&mut self) {
        while !*self.lost.borrow_and_update() {
            if self.lost.changed().await.is_err() {
                break;
            }
        }
    }
}

pub async fn acquire_migration_lock_raw(config: &DatabaseConfig) -> Result<DatabaseLock, String> {
    acquire_lock_raw(config, false)
        .await?
        .ok_or_else(|| "migration requires a remote target".into())
}

pub async fn acquire_instance_lock_raw(
    config: &DatabaseConfig,
    _directory: &Path,
) -> Result<Option<DatabaseLock>, String> {
    acquire_lock_raw(config, true).await
}

async fn acquire_lock_raw(
    config: &DatabaseConfig,
    stop_serving_gateway: bool,
) -> Result<Option<DatabaseLock>, String> {
    validate_basic_url(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    if config.kind == DatabaseKind::Sqlite {
        return Ok(None);
    }
    install_drivers();
    let mut connection = bounded_connect(&config.url).await?;
    acquire_temporary_lock(&mut connection, config.kind).await?;
    let (lost_tx, lost) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let probe = tokio::time::timeout(
                Duration::from_secs(5),
                sqlx::query("SELECT 1").execute(&mut connection),
            )
            .await;
            // The probe's own reason goes with the loss: a server that is
            // restarting, out of disk space or out of connection slots reads
            // differently from a network that merely timed out.
            let lost = match probe {
                Ok(Ok(_)) => None,
                Err(_) => Some("database connection timed out".to_string()),
                Ok(Err(error)) => Some(sanitize_error(&error.to_string())),
            };
            if let Some(reason) = lost {
                if stop_serving_gateway {
                    eprintln!(
                        "database instance lock connection lost ({reason}); stopping gateway"
                    );
                    std::process::exit(1);
                }
                let _ = lost_tx.send(true);
                break;
            }
        }
    });
    Ok(Some(DatabaseLock { task, lost }))
}

fn probe_data_directory(directory: &Path) -> Result<(), String> {
    if !directory.is_dir() {
        return Err("data directory is unavailable".into());
    }
    let mut random = [0u8; 8];
    rand::rng().fill_bytes(&mut random);
    let path = directory.join(format!(".sepia-write-probe-{}", hex::encode(random)));
    let result = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .and_then(|mut file| {
            use std::io::Write;
            file.write_all(b"probe")?;
            file.sync_all()
        })
        .map(|_| ());
    let _ = std::fs::remove_file(&path);
    result.map_err(|_| "data directory is not writable; database switching is disabled".to_string())
}

// ---------------------------------------------------------------------------
// Transition record
// ---------------------------------------------------------------------------

pub fn read_transition(directory: &Path) -> Result<Option<TransitionState>, String> {
    let bytes = match std::fs::read(transition_path(directory)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err("database transition record could not be read".into()),
    };
    let mut state: TransitionState = serde_json::from_slice(&bytes)
        .map_err(|_| "database transition record is invalid".to_string())?;
    state.message = sanitize_message(&state.message);
    Ok(Some(state))
}

pub fn write_transition(directory: &Path, state: &TransitionState) -> Result<(), String> {
    let mut state = state.clone();
    state.message = sanitize_message(&state.message);
    if matches!(
        state.phase,
        TransitionPhase::Complete | TransitionPhase::Failed | TransitionPhase::FailedStopped
    ) {
        // A finished transition no longer needs the target credentials. The
        // previous connection stays private until the next switch or an
        // explicit reset, so manual rollback remains possible.
        state.target.url.clear();
    }
    let bytes = serde_json::to_vec(&state)
        .map_err(|_| "database transition record could not be encoded".to_string())?;
    atomic_write(&transition_path(directory), &bytes)
}

pub fn begin_transition(
    directory: &Path,
    previous: DatabaseConfig,
    target: DatabaseConfig,
    mode: &str,
) -> Result<TransitionState, String> {
    if let Some(existing) = read_transition(directory)?
        && existing.phase.blocks_new_transition()
    {
        return Err("a database transition is already active".into());
    }
    let now = chrono::Utc::now().timestamp();
    let mut random = [0u8; 32];
    rand::rng().fill_bytes(&mut random);
    let state = TransitionState {
        id: hex::encode(random),
        phase: TransitionPhase::Prepared,
        message: "database switch prepared".into(),
        started_at: now,
        updated_at: now,
        attempt: 0,
        mode: mode.into(),
        previous,
        target,
        rollback_attempted: false,
    };
    write_transition(directory, &state)?;
    Ok(state)
}

pub fn update_transition(
    directory: &Path,
    state: &mut TransitionState,
    phase: TransitionPhase,
    message: &str,
) -> Result<(), String> {
    state.phase = phase;
    state.message = sanitize_message(message);
    state.updated_at = chrono::Utc::now().timestamp();
    if matches!(
        phase,
        TransitionPhase::Complete | TransitionPhase::Failed | TransitionPhase::FailedStopped
    ) {
        // Keep `previous` for rollback; the target URL is no longer useful.
        state.target.url.clear();
    }
    write_transition(directory, state)
}

/// Escape hatch used before any database connection: removes the console
/// selection so `SEPIA_DATABASE_URL` or the default SQLite file takes over,
/// while retaining a sanitized transition summary for diagnosis.
pub fn reset_config(directory: &Path) -> Result<(), String> {
    let mut failure = None;
    match std::fs::remove_file(config_path(directory)) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => failure = Some("database configuration file could not be removed".to_string()),
    }
    match read_transition(directory) {
        Ok(Some(mut state)) => {
            // Reset is an escape hatch: report a normal failure rather than
            // latching the failed-stopped state, so a CLI restart serves.
            if state.phase != TransitionPhase::Complete {
                state.phase = TransitionPhase::Failed;
                state.message = "database configuration reset by the operator".into();
                state.updated_at = chrono::Utc::now().timestamp();
            }
            state.previous.url.clear();
            state.target.url.clear();
            if let Err(message) = write_transition(directory, &state) {
                failure.get_or_insert(message);
            }
        }
        Ok(None) => {}
        Err(_) => {
            // A corrupt record cannot be sanitized; the reset must still work.
            let _ = std::fs::remove_file(transition_path(directory));
        }
    }
    match failure {
        Some(message) => Err(message),
        None => Ok(()),
    }
}

pub fn save_config(directory: &Path, config: &DatabaseConfig) -> Result<(), String> {
    validate_config(&config.kind, &config.url)?;
    ensure_sqlite_inside_directory(directory, config)?;
    let bytes = serde_json::to_vec(config)
        .map_err(|_| "database configuration could not be encoded".to_string())?;
    atomic_write(&config_path(directory), &bytes)
}

/// Applies a pending rollback recorded in a persisted transition before
/// startup connects to any database. Draining, migrating, and switches whose
/// previous configuration could not yet be restored (kept in `Draining` with
/// the same previous/target pair) retry writing the previous configuration.
/// On failure the record stays retryable and startup must not proceed onto the
/// target configuration.
pub fn apply_startup_rollback(directory: &Path, state: &mut TransitionState) -> Result<(), String> {
    if !matches!(
        state.phase,
        TransitionPhase::Draining | TransitionPhase::Migrating
    ) {
        return Ok(());
    }
    restore_config(directory, &state.previous).map_err(|_| {
        "the previous database configuration could not be restored; restart to retry".to_string()
    })?;
    state.rollback_attempted = true;
    Ok(())
}

/// Rollback write used by startup and the transition owner. Unlike
/// [`save_config`] (the strict UI form) it accepts the effective configuration,
/// including a trusted absolute SQLite URL from `SEPIA_DATABASE_URL`.
pub fn restore_config(directory: &Path, config: &DatabaseConfig) -> Result<(), String> {
    validate_basic_url(&config.url)?;
    let parsed = DatabaseKind::from_url(&config.url)?;
    if parsed != config.kind {
        return Err("database URL scheme does not match the selected backend".into());
    }
    ensure_preflight_sqlite_target(directory, config)?;
    let bytes = serde_json::to_vec(config)
        .map_err(|_| "database configuration could not be encoded".to_string())?;
    atomic_write(&config_path(directory), &bytes)
}

/// Create missing directories with owner-only access on Unix. Leave existing
/// permissions unchanged for the private file checks.
pub fn create_data_directory(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(path)
}

/// Writes a private auxiliary file (e.g. the bootstrap-token handoff) with the
/// same atomic replacement and restricted permissions as the database
/// configuration, creating missing parent directories as needed.
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    atomic_write(path, bytes)
}

/// Startup only, before background writers start. Leave recent files alone
/// in case another process is still finishing a configuration write.
pub(crate) fn remove_stale_atomic_writes(directory: &Path) {
    const GRACE: Duration = Duration::from_secs(5 * 60);
    const TARGETS: &[&str] = &[
        CONFIG_FILE,
        TRANSITION_FILE,
        "backup-config.json",
        "backup-remote.json",
        "backup-recovery-key.json",
        "backup-schedule.json",
        "bootstrap-token",
        "restore-staged-master-key",
        "restore-transition.json",
        "development-master-key",
        "master-key",
    ];
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some((target, random)) = name
            .to_str()
            .and_then(|name| name.strip_prefix('.'))
            .and_then(|name| name.strip_suffix(".tmp"))
            .and_then(|name| name.rsplit_once('.'))
        else {
            continue;
        };
        if !TARGETS.contains(&target)
            || random.len() != 16
            || !random
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_file()
            && metadata
                .modified()
                .ok()
                .and_then(|time| time.elapsed().ok())
                .is_some_and(|age| age >= GRACE)
            && let Err(error) = std::fs::remove_file(entry.path())
        {
            eprintln!("interrupted {target} write could not be removed: {error}");
        }
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "database configuration path is invalid".to_string())?;
    create_data_directory(parent)
        .map_err(|_| "database configuration directory is unavailable".to_string())?;
    let mut random = [0u8; 8];
    rand::rng().fill_bytes(&mut random);
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "database".into());
    let temporary = parent.join(format!(".{file_name}.{}.tmp", hex::encode(random)));
    // A collision never transfers ownership of the candidate to this writer.
    let mut pending = crate::private_file::PrivateFile::create(&temporary)
        .map_err(|_| "database configuration file could not be created".to_string())?;
    {
        use std::io::Write;
        let file = pending.writer();
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|_| "database configuration file could not be written".to_string())?;
    }
    pending.close();
    pending
        .verify()
        .map_err(|_| "database configuration permissions could not be set".to_string())?;
    replace_file(&temporary, path)?;
    pending.release();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|_| "database configuration permissions could not be set".to_string())?;
    }
    #[cfg(windows)]
    restrict_windows_acl(path)?;
    Ok(())
}

/// Publish `source` at `destination`, replacing any existing file. Unix
/// `rename` replaces atomically; Windows `rename` does not, so the swap uses
/// `ReplaceFileW` with the same fallback the update marker uses.
fn replace_file(source: &Path, destination: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if destination.exists() {
            return windows_replace_file(source, destination)
                .map_err(|_| "database configuration file could not be replaced".into());
        }
    }
    std::fs::rename(source, destination)
        .map_err(|_| "database configuration file could not be replaced".to_string())
}

#[cfg(windows)]
fn windows_replace_file(source: &Path, destination: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn ReplaceFileW(
            replaced_file_name: *const u16,
            replacement_file_name: *const u16,
            backup_file_name: *const u16,
            replace_flags: u32,
            exclude: *mut core::ffi::c_void,
            reserved: *mut core::ffi::c_void,
        ) -> i32;
    }

    fn wide(path: &Path) -> Vec<u16> {
        let mut units: Vec<u16> = path.as_os_str().encode_wide().collect();
        units.push(0);
        units
    }

    let replaced = wide(destination);
    let replacement = wide(source);
    // SAFETY: both buffers are NUL-terminated UTF-16 and outlive the call; no
    // backup file is requested and the reserved pointers are NULL.
    let replaced_ok = unsafe {
        ReplaceFileW(
            replaced.as_ptr(),
            replacement.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if replaced_ok == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

#[cfg(windows)]
fn restrict_windows_acl(path: &Path) -> Result<(), String> {
    let sid = current_windows_sid()?;
    let output = std::process::Command::new("icacls")
        .arg(path)
        .args(["/inheritance:r", "/grant:r"])
        .arg(format!("*{sid}:F"))
        .output()
        .map_err(|_| "database configuration permissions could not be restricted".to_string())?;
    if !output.status.success() {
        return Err("database configuration permissions could not be restricted".into());
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn current_windows_sid() -> Result<String, String> {
    static SID: LazyLock<Result<String, String>> = LazyLock::new(|| {
        let output = std::process::Command::new("whoami")
            .args(["/user", "/fo", "csv", "/nh"])
            .output()
            .map_err(|_| "current user could not be identified".to_string())?;
        if !output.status.success() {
            return Err("current user could not be identified".into());
        }
        let text = String::from_utf8_lossy(&output.stdout);
        text.split('"')
            .map(str::trim)
            .find(|field| field.starts_with("S-1-"))
            .map(str::to_string)
            .ok_or_else(|| "current user could not be identified".to_string())
    });
    SID.clone()
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

/// Removes connection-string-shaped tokens and control characters. Messages
/// come from internal code and driver errors; neither may reach the status API
/// or a log with credentials attached.
pub fn sanitize_message(message: &str) -> String {
    let cleaned: String = message
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let redacted = cleaned
        .split_whitespace()
        .map(|token| {
            if token.contains("://") {
                "<redacted>"
            } else {
                token
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    if redacted.chars().count() > MESSAGE_LIMIT {
        let mut truncated: String = redacted.chars().take(MESSAGE_LIMIT).collect();
        truncated.push('…');
        truncated
    } else {
        redacted
    }
}

/// A driver error named by what went wrong, in one of the fixed phrases a
/// log or the status API may show: the error itself can carry the account,
/// the host or the password. An error of a kind not listed here stays the
/// generic failure.
pub fn sanitize_error(error: &str) -> String {
    let lower = error.to_ascii_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        "database connection timed out".into()
    } else if lower.contains("authentication")
        || lower.contains("credentials")
        || lower.contains("access denied for user")
    {
        "database authentication failed".into()
    } else if lower.contains("permission")
        || lower.contains("privilege")
        || lower.contains("denied")
    {
        "database account lacks the required privileges".into()
    } else if lower.contains("does not exist")
        || lower.contains("unknown database")
        || lower.contains("no such database")
    {
        "target database does not exist".into()
    } else if lower.contains("connection refused")
        || lower.contains("unreachable")
        || lower.contains("name or service not known")
        || lower.contains("failed to lookup")
    {
        "target database is unreachable".into()
    } else if lower.contains("in recovery mode")
        || lower.contains("not yet accepting connections")
        || lower.contains("in startup process")
    {
        "target database is restarting and not accepting connections yet".into()
    } else if lower.contains("no space left on device")
        || lower.contains("disk full")
        || lower.contains("out of disk space")
        || lower.contains("database or disk is full")
    {
        "target database host has no free disk space".into()
    } else if lower.contains("too many clients")
        || lower.contains("too many connections")
        || lower.contains("connection slots are reserved")
    {
        "target database has no free connection slots".into()
    } else if lower.contains("connection reset")
        || lower.contains("broken pipe")
        || lower.contains("closed the connection")
        || lower.contains("unexpected end of file")
        || lower.contains("unexpected eof")
        || lower.contains("terminating connection")
    {
        "database server closed the connection".into()
    } else if lower.contains("already exists") || lower.contains("duplicate") {
        "target database schema is not empty".into()
    } else {
        "database connection or preflight failed".into()
    }
}

fn kind_name(kind: DatabaseKind) -> &'static str {
    match kind {
        DatabaseKind::Sqlite => "sqlite",
        DatabaseKind::Postgres => "postgres",
        DatabaseKind::MySql => "mysql",
    }
}
