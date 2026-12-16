// HttpClient::get_files: whole files together, large ones in ranges of one version;
// small, empty and missing files, servers without ranges or exact versions, retries.
#include "../support/LoopbackHttpServer.hpp"
#include "vc_reader/native/http.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

using vcr::test::LoopbackHttpServer;
using Response = LoopbackHttpServer::Response;
namespace fs = std::filesystem;

namespace {
constexpr std::size_t kProbe = 64 << 10, kPart = 100000;

std::string pattern(std::size_t size, unsigned seed)
{
    std::string out(size, '\0');
    unsigned state = seed;
    for (auto& c : out) c = static_cast<char>((state = state * 1664525u + 1013904223u) >> 24);
    return out;
}

template <class F> bool throws(F&& f)
{
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
}  // namespace

int main()
{
    const fs::path root = fs::temp_directory_path() / ("vcr-http-files-" + std::to_string(::getpid()));
    fs::create_directories(root);
    // Sizes around the first range and the part boundaries.
    const std::vector<std::size_t> sizes{0, 1, kProbe - 1, kProbe, kProbe + 1, kProbe + kPart, kProbe + kPart + 1, 1234567};
    std::vector<std::string> names, contents;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        names.push_back("file" + std::to_string(i));
        contents.push_back(pattern(sizes[i], static_cast<unsigned>(i + 1)));
        std::ofstream(root / names.back(), std::ios::binary) << contents.back();
    }
    LoopbackHttpServer server;
    server.serveDirectory(root);
    std::vector<std::string> urls;
    for (const auto& name : names) urls.push_back(server.url() + "/" + name);
    urls.push_back(server.url() + "/missing");

    vcr::HttpOptions options;
    options.connections = 5;
    options.retries = 1;
    vcr::HttpClient client(options);
    const auto same = [&] {
        const auto files = client.get_files(urls, kPart);
        CHECK(files.size() == urls.size());
        CHECK(!files.back());
        for (std::size_t i = 0; i < sizes.size(); ++i)
            CHECK(files[i] && std::string(files[i]->begin(), files[i]->end()) == contents[i]);
    };
    const auto count = [&](std::size_t i) { return server.requestCount("/" + names[i]); };

    // Exact versions, as on S3: one request up to the first range, else one more per part.
    server.sendETags();
    same();
    CHECK(count(1) == 1 && count(3) == 1);
    CHECK(count(4) == 2 && count(5) == 2 && count(6) == 3);
    CHECK(count(7) == 1 + (sizes[7] - kProbe + kPart - 1) / kPart);
    for (const auto& request : server.requests())
        if (!request.header("range").empty() && !request.header("range").starts_with("bytes=0-"))
            CHECK(request.header("if-match").starts_with("\""));

    // No exact version: a larger file is read again, in one request.
    for (const bool weak : {false, true}) {
        server.sendETags(false);
        server.sendWeakETag(weak ? "v" : "");
        server.clearRequests();
        same();
        CHECK(count(3) == 1 && count(7) == 2);
    }
    server.sendWeakETag("");

    // A server that ignores ranges answers the first request with the whole file.
    server.setHandler([&](const LoopbackHttpServer::Request& request) -> std::optional<Response> {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (request.path == "/" + names[i]) return Response{200, contents[i], {{"ETag", "\"v\""}}, false};
        return std::nullopt;
    });
    server.clearRequests();
    same();
    for (std::size_t i = 0; i < names.size(); ++i) CHECK(count(i) == 1);

    // A part that fails once is asked for again; one that keeps failing fails the call.
    const std::string large = "/" + names[7];
    server.sendETags();
    std::atomic<int> failures{1};
    server.setHandler([&](const LoopbackHttpServer::Request& request) -> std::optional<Response> {
        if (request.path == large && !request.header("range").starts_with("bytes=0-") && failures-- > 0)
            return Response{503, "busy", {}, false};
        return std::nullopt;
    });
    same();
    failures = 1000;
    CHECK(throws([&] { (void)client.get_files(urls, kPart); }));

    // Parts of two versions are never joined, whether the server checks If-Match or not.
    for (const bool checks : {true, false}) {
        server.setHandler([&, checks](const LoopbackHttpServer::Request& request) -> std::optional<Response> {
            if (request.path != large || request.header("range").starts_with("bytes=0-")) return std::nullopt;
            if (checks) return Response{412, "", {}, false};
            const auto range = request.header("range");
            const std::size_t first = std::stoull(range.substr(6)), last = std::stoull(range.substr(range.find('-') + 1));
            return Response{206, std::string(last - first + 1, 'n'), {{"ETag", "\"new\""}}, false};
        });
        CHECK(throws([&] { (void)client.get_files(urls, kPart); }));
    }

    // Denied files raise as get() does.
    server.setHandler([&](const LoopbackHttpServer::Request&) -> std::optional<Response> { return Response{403, "no", {}, false}; });
    bool denied = false;
    try {
        (void)client.get_files({urls[7]});
    } catch (const vcr::HttpDenied&) {
        denied = true;
    }
    CHECK(denied);
    CHECK(client.get_files({}).empty());
    fs::remove_all(root);
    std::puts("get_files: whole, ranged, unversioned, missing, retried and changed files");
    return 0;
}
