#pragma once
#include <filesystem>
#include <memory>
#include <string>
namespace vcr::catalog {
struct OpenDataManifest;
std::string readCatalogFile(const std::filesystem::path&);
// cachedManifest for a manifest read with its own source URL: the file parsed once
// per version and source, and shared; nullptr when it is missing or invalid.
std::shared_ptr<const OpenDataManifest> cachedManifestFile(const std::filesystem::path& file, const std::string& source);
}
