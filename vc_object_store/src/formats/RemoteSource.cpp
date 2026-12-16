#include "formats/RemoteSource.hpp"
#include "formats/GeometryInput.hpp"
#include <vc_reader/native/platform_io.hpp>
#include <vc_reader/catalog.hpp>
#include <vc_reader/native/http.hpp>
#include <vc_reader/native/atomic_file.hpp>

namespace vc::objects::formats {
bool isRemoteSource(const std::string& location)
{
    return location.starts_with("http://") || location.starts_with("https://") || location.starts_with("s3://");
}

static void fetchRemoteSurface(const std::string& location, const std::filesystem::path& directory)
{
    auto base = vcr::catalog::resolveOpenDataUrl(location);
    base = vcr::withoutTrailingSlashes(std::move(base), true);
    // Request slots of its own, so that a download does not take those of the volume on screen.
    vcr::HttpOptions options;
    options.connections = 12;
    const auto client = vcr::httpClient(options);
    const auto save = [&](const std::string& name, const std::optional<std::vector<std::uint8_t>>& body, bool required) {
        if (body) vcr::atomic_write((directory / name).string(), body->data(), body->size());
        else if (required) throw std::runtime_error("remote surface is missing " + name + ": " + base);
    };
    // meta.json first: without it there is no surface to download.
    save("meta.json", client->get_files({base + "/meta.json"}).front(), true);
    const std::vector<std::string> names{"x.tif", "y.tif", "z.tif", "mask.tif"};
    std::vector<std::string> urls;
    for (const auto& name : names) urls.push_back(base + "/" + name);
    const auto files = client->get_files(urls);
    for (std::size_t k = 0; k < names.size(); ++k) save(names[k], files[k], names[k] != "mask.tif");
}

Prepared readRemoteSurfaceGeometry(const std::string& location)
{
    namespace fs = std::filesystem;
    struct Staging {
        fs::path path;
        ~Staging() { std::error_code ignored; fs::remove_all(path, ignored); }
    } staging{vcr::platform::make_temp_directory((fs::temp_directory_path() / "vc-remote-surface-XXXXXX").string())};
    fetchRemoteSurface(location, staging.path);
    return surfaceGeometry(staging.path);
}
}
