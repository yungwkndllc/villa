#pragma once
#include <filesystem>
#include <memory>
#include <string>
namespace vcr::catalog {
struct OpenDataManifest;
struct CatalogLoadOptions;
std::string readCatalogFile(const std::filesystem::path&);
// cachedManifest for a manifest read with its own source URL: the file parsed once
// per version and source, and shared; nullptr when it is missing or invalid.
std::shared_ptr<const OpenDataManifest> cachedManifestFile(const std::filesystem::path& file, const std::string& source);
// loadCatalog for an http(s) source, with the manifest shared rather than copied:
// the cache file's manifest is cachedManifestFile's.
struct SharedCatalogLoad {
    std::shared_ptr<const OpenDataManifest> manifest;
    bool fromCache = false;
    bool onDisk = false;
    std::string warning;
};
SharedCatalogLoad loadCatalogShared(const std::string& source, const CatalogLoadOptions& options);
}
