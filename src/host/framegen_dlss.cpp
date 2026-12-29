#include "host/framegen_dlss.h"

#if defined(_WIN32)

#include "core/config.h"
#include "host/framegen_clock.h"
#include "core/portable.h"
#include "hle/fs.h"
#include "host/window.h"
#include "log.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace dlssg {
namespace {

using Clock = std::chrono::steady_clock;

// ---- NGX's own interface, as far as it is used here -------------------------
// Declared here: NVIDIA's headers are not in the repository.

constexpr int kFeatureFrameGeneration = 11;
constexpr unsigned kNgxOk = 1;

// NVSDK_NGX_Parameter by its table's slots: a class of Microsoft's compiler,
// which lays overloads out last to first.
struct Params {
    void** table;
    template <class T>
    void call(int slot, const char* n, T v) {
        reinterpret_cast<void (*)(Params*, const char*, T)>(table[slot])(this, n, v);
    }
    void ptr(const char* n, void* v) { call<void*>(0, n, v); }
    void u32(const char* n, unsigned v) { call<unsigned>(4, n, v); }
    void f32(const char* n, float v) { call<float>(6, n, v); }
    unsigned get(const char* n, int* v) {
        return reinterpret_cast<unsigned (*)(Params*, const char*, int*)>(table[11])(this, n, v);
    }
};
struct Handle;
// NVSDK_NGX_Resource_VK holding an image view.
struct Resource {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    unsigned width, height;
    int type;  // 0: an image view
    bool read_write;
};
static_assert(offsetof(Resource, width) == 40 && offsetof(Resource, type) == 48);

using GetParamsFn = unsigned (*)(Params**);
using DestroyParamsFn = unsigned (*)(Params*);
using CreateFn = unsigned (*)(VkDevice, VkCommandBuffer, int, Params*, Handle**);
using EvaluateFn = unsigned (*)(VkCommandBuffer, const Handle*, const Params*, void*);
using ReleaseFn = unsigned (*)(Handle*);

struct Ngx {
    GetParamsFn capabilities = nullptr, allocate = nullptr;
    DestroyParamsFn destroy = nullptr;
    CreateFn create = nullptr;
    EvaluateFn evaluate = nullptr;
    ReleaseFn release = nullptr;
} g_ngx;

bool g_chosen = false, g_available = false;
std::string g_reason = "not looked for yet";
bool g_metering = false;  // VK_NV_present_metering
bool g_make_networks = false;  // an RTX 30: its networks are made here

// ---- An RTX 30's networks ---------------------------------------------------

// The driver's CUDA, for its PTX compiler alone; loaded at the first network
// not kept from an earlier run, its context gone with `cuda_done`.
struct Cuda {
    HMODULE dll = nullptr;
    void* context = nullptr;
    int (*init)(unsigned) = nullptr;
    int (*device)(int*, int) = nullptr;
    int (*capability)(int*, int*, int) = nullptr;
    int (*context_create)(void**, unsigned, int) = nullptr;
    int (*context_destroy)(void*) = nullptr;
    int (*push)(void*) = nullptr;
    int (*pop)(void**) = nullptr;
    int (*link_create)(unsigned, int*, void**, void**) = nullptr;
    int (*link_add)(void*, int, void*, std::size_t, const char*, unsigned, int*, void**) = nullptr;
    int (*link_complete)(void*, void**, std::size_t*) = nullptr;
    int (*link_destroy)(void*) = nullptr;
} g_cuda;
std::mutex g_cuda_mu;

template <class F>
bool look(HMODULE h, const char* n, F& f) {
    f = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(h, n)));
    return f != nullptr;
}

bool cuda_load() {
    if (g_cuda.dll) return true;
    HMODULE h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    Cuda& c = g_cuda;
    if (!h || !look(h, "cuInit", c.init) || !look(h, "cuDeviceGet", c.device) || !look(h, "cuDeviceComputeCapability", c.capability) ||
        !look(h, "cuCtxCreate_v2", c.context_create) || !look(h, "cuCtxDestroy_v2", c.context_destroy) ||
        !look(h, "cuCtxPushCurrent_v2", c.push) || !look(h, "cuCtxPopCurrent_v2", c.pop) || !look(h, "cuLinkCreate_v2", c.link_create) ||
        !look(h, "cuLinkAddData_v2", c.link_add) || !look(h, "cuLinkComplete", c.link_complete) ||
        !look(h, "cuLinkDestroy", c.link_destroy) || c.init(0) != 0)
        return false;
    c.dll = h;
    return true;
}

void cuda_done() {
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (g_cuda.context) g_cuda.context_destroy(g_cuda.context);
    g_cuda.context = nullptr;
}

template <class T>
T rd(const std::uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// A fat binary's compressed member (LZ4's block format).
bool unpack(const std::uint8_t* in, std::size_t n, std::size_t want, std::string& out) {
    if (want > (64u << 20)) return false;
    out.clear();
    out.reserve(want);
    std::size_t p = 0;
    const auto more = [&](std::size_t& len) {
        std::uint8_t x;
        do {
            if (p >= n) return false;
            x = in[p++];
            len += x;
        } while (x == 255);
        return true;
    };
    while (p < n) {
        const std::uint8_t token = in[p++];
        std::size_t len = token >> 4;
        if (len == 15 && !more(len)) return false;
        if (len > n - p || len > want - out.size()) return false;
        out.append(reinterpret_cast<const char*>(in + p), len);
        p += len;
        if (p >= n) break;
        if (n - p < 2) return false;
        const std::size_t back = rd<std::uint16_t>(in + p);
        p += 2;
        std::size_t match = 4 + (token & 15);
        if ((token & 15) == 15 && !more(match)) return false;
        if (!back || back > out.size() || match > want - out.size()) return false;
        while (match--) out.push_back(out[out.size() - back]);
    }
    return out.size() == want;
}

constexpr char kAda[] = ".target sm_89", kAmpere[] = ".target sm_86";

// The PTX for Ada in the fat binary at `b`, its target Ampere; "" when it has
// none, or anything this card runs as it is: DLSS's own networks pass here
// too, and carry NVIDIA's builds for Ampere.
std::string ptx_for_ampere(const std::uint8_t* b, std::size_t n) {
    if (n < 16 || rd<std::uint32_t>(b) != 0xBA55ED50u) return {};
    std::size_t at = rd<std::uint16_t>(b + 6);
    const std::uint64_t body = rd<std::uint64_t>(b + 8);
    if (at < 16 || at > n || body > n - at) return {};
    const std::size_t end = at + static_cast<std::size_t>(body);
    for (std::size_t q = at; q + 64 <= end;) {
        const auto header = rd<std::uint32_t>(b + q + 4);
        const auto payload = rd<std::uint64_t>(b + q + 8);
        if (header < 64 || header > end - q || payload > end - q - header || rd<std::uint32_t>(b + q + 28) <= 86) return {};
        q += header + static_cast<std::size_t>(payload);
    }
    while (at + 64 <= end) {
        const auto kind = rd<std::uint16_t>(b + at);
        const auto header = rd<std::uint32_t>(b + at + 4);
        const auto payload = rd<std::uint64_t>(b + at + 8);
        if (header < 64 || header > end - at || payload > end - at - header) return {};
        if (kind == 1 && rd<std::uint32_t>(b + at + 28) == 89) {
            const auto packed = rd<std::uint32_t>(b + at + 16);
            std::string s;
            if (rd<std::uint64_t>(b + at + 40) & 0x2000) {
                if (packed > payload || !unpack(b + at + header, packed, static_cast<std::size_t>(rd<std::uint64_t>(b + at + 56)), s)) return {};
            } else {
                s.assign(reinterpret_cast<const char*>(b + at + header), static_cast<std::size_t>(packed && packed <= payload ? packed : payload));
            }
            while (!s.empty() && !s.back()) s.pop_back();
            const std::size_t t = s.find(kAda);
            if (t == std::string::npos || s.find(kAda, t + 1) != std::string::npos) return {};
            return s.replace(t, sizeof(kAda) - 1, kAmpere);
        }
        at += header + static_cast<std::size_t>(payload);
    }
    return {};
}

bool compile(const std::string& ptx, std::string& out) {
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (!cuda_load()) return false;
    Cuda& c = g_cuda;
    void* was = nullptr;
    if (!c.context) {
        int d = 0;
        if (c.device(&d, 0) != 0 || c.context_create(&c.context, 0, d) != 0) return false;
        c.pop(&was);
    }
    if (c.push(c.context) != 0) return false;
    int option = 9;  // CU_JIT_TARGET
    void* value = reinterpret_cast<void*>(static_cast<std::uintptr_t>(86));
    void* link = nullptr;
    bool ok = false;
    if (c.link_create(1, &option, &value, &link) == 0) {
        void* image = nullptr;
        std::size_t size = 0;
        std::string text = ptx;
        if (c.link_add(link, 1, text.data(), text.size() + 1, "dlssg", 0, nullptr, nullptr) == 0 && c.link_complete(link, &image, &size) == 0 &&
            image && size) {
            out.assign(static_cast<const char*>(image), size);
            ok = true;
        }
        c.link_destroy(link);
    }
    c.pop(&was);
    return ok;
}

std::atomic<unsigned> g_made{0}, g_kept{0}, g_failed{0};

// The network for this card: from an earlier run's file, else compiled and kept.
bool network(const std::string& ptx, std::string& out) {
    std::uint64_t h = 1469598103934665603ull;
    for (const char ch : ptx) h = (h ^ static_cast<std::uint8_t>(ch)) * 1099511628211ull;
    char name[48];
    std::snprintf(name, sizeof(name), "%016llx-%zx.cubin", static_cast<unsigned long long>(h), ptx.size());
    const std::filesystem::path dir = std::filesystem::path(hle_fs_data_root() ? hle_fs_data_root() : ".") / "bbhost" / "dlssg-sm86";
    std::error_code ec;
    {
        std::ifstream f(dir / name, std::ios::binary);
        if (f) {
            out.assign(std::istreambuf_iterator<char>(f), {});
            if (out.size() > 64 && !std::memcmp(out.data(), "\x7f" "ELF", 4)) {
                ++g_kept;
                return true;
            }
        }
    }
    if (!compile(ptx, out)) return false;
    ++g_made;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path part = dir / (std::string(name) + ".part");
    {
        std::ofstream f(part, std::ios::binary);
        f.write(out.data(), static_cast<std::streamsize>(out.size()));
        if (!f) return true;
    }
    std::filesystem::rename(part, dir / name, ec);
    return true;
}

PFN_vkGetDeviceProcAddr g_next_gdpa = nullptr;
std::atomic<PFN_vkCreateCuModuleNVX> g_create_module{nullptr};

VKAPI_ATTR VkResult VKAPI_CALL create_module(VkDevice device, const VkCuModuleCreateInfoNVX* info, const VkAllocationCallbacks* a,
                                             VkCuModuleNVX* module) {
    VkCuModuleCreateInfoNVX use = *info;
    std::string made;
    if (const std::string ptx = ptx_for_ampere(static_cast<const std::uint8_t*>(info->pData), info->dataSize); !ptx.empty()) {
        if (network(ptx, made)) {
            use.pData = made.data();
            use.dataSize = made.size();
        } else if (g_failed.fetch_add(1) < 4) {
            host_log("framegen: DLSS: a network of %zu bytes could not be made for this card", static_cast<std::size_t>(info->dataSize));
        }
    }
    return g_create_module.load(std::memory_order_acquire)(device, &use, a, module);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL look_up(VkDevice device, const char* name) {
    const PFN_vkVoidFunction f = g_next_gdpa(device, name);
    if (f && !std::strcmp(name, "vkCreateCuModuleNVX")) {
        g_create_module.store(reinterpret_cast<PFN_vkCreateCuModuleNVX>(f), std::memory_order_release);
        return reinterpret_cast<PFN_vkVoidFunction>(&create_module);
    }
    return f;
}

bool poke(std::uint8_t* at, std::uint8_t from, std::uint8_t to) {
    DWORD was = 0;
    if (*at != from || !VirtualProtect(at, 1, PAGE_EXECUTE_READWRITE, &was)) return false;
    *at = to;
    VirtualProtect(at, 1, was, &was);
    FlushInstructionCache(GetCurrentProcess(), at, 1);
    return true;
}

// The least architecture the runtime names, Ada (0x190), told as Ampere
// (0x170): an export of six bytes, `mov eax, 0x190; ret`, and nothing else is.
bool open_for_ampere(HMODULE runtime) {
    auto* f = reinterpret_cast<std::uint8_t*>(reinterpret_cast<void*>(GetProcAddress(runtime, "NVSDK_NGX_GetGPUArchitecture")));
    static constexpr std::uint8_t kWant[6] = {0xb8, 0x90, 0x01, 0x00, 0x00, 0xc3};
    return f && !std::memcmp(f, kWant, sizeof(kWant)) && poke(f + 1, 0x90, 0x70);
}

// ---- The swapchain and its pictures -----------------------------------------

constexpr std::uint32_t kFrames = 6;   // images the presenter draws into in turn: up to four on their way through the card, two shown
constexpr std::uint32_t kInputs = 8;   // depth and motion pairs
constexpr std::uint32_t kShows = 6;    // pictures on their way to the display

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
struct Pair {
    Image depth, motion;
    std::uint32_t w = 0, h = 0;
    FramegenInputs in{};
};
struct Frame {
    Image drawn, made;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::uint64_t value = 0;  // the timeline's once its generation has run
    bool busy = false;        // the presenter's or the showing thread's (g_mu)
};
struct Show {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool pending = false;
};
struct Item {
    std::uint32_t frame = 0;
    std::uint64_t value = 0;
    bool generated = false;
    std::uint64_t id = 0;  // the game's frame
    Clock::time_point at{};
};

VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkDevice g_device = VK_NULL_HANDLE;
// The generation runs on a compute-only family's queue where there is one:
// beside the game's next frame, not behind it. On the graphics family's, with
// the card full, it was done a frame late - 598 generated pictures of 600 left
// out (an RTX 3080 at 95%, 2026-12-29).
VkQueue g_eval_queue = VK_NULL_HANDLE, g_show_queue = VK_NULL_HANDLE;
std::uint32_t g_families[2] = {};  // the graphics one, which draws and shows, and the generation's
VkSwapchainKHR g_swapchain = VK_NULL_HANDLE;
VkFormat g_format = VK_FORMAT_UNDEFINED;
VkExtent2D g_extent{};
bool g_hdr = false;
VkCommandPool g_eval_pool = VK_NULL_HANDLE, g_show_pool = VK_NULL_HANDLE;
VkSemaphore g_timeline = VK_NULL_HANDLE;
std::uint64_t g_value = 0;
Frame g_frames[kFrames];
Pair g_pairs[kInputs];
std::uint32_t g_pair_at = 0;
Show g_shows[kShows];
std::uint32_t g_show_at = 0;
std::vector<VkImage> g_images;
std::vector<VkSemaphore> g_drawn_sems;
Params* g_params = nullptr;
Handle* g_feature = nullptr;
bool g_eval_failed = false;

std::mutex g_mu;
std::condition_variable g_cv;
std::deque<Item> g_queue;
bool g_quit = false;
std::atomic<int> g_result{VK_SUCCESS};
std::atomic<std::uint64_t> g_shown{0};
std::thread g_thread;

std::uint32_t memory_type(std::uint32_t bits) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g_phys, &mp);
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
    return UINT32_MAX;
}

void drop(Image& i) {
    if (i.view) vkDestroyImageView(g_device, i.view, nullptr);
    if (i.image) vkDestroyImage(g_device, i.image, nullptr);
    if (i.memory) vkFreeMemory(g_device, i.memory, nullptr);
    i = Image{};
}

bool make(Image& i, VkFormat format, std::uint32_t w, std::uint32_t h, VkImageUsageFlags usage) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {w, h, 1};
    ici.mipLevels = ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.usage = usage;
    if (g_families[0] != g_families[1]) {
        ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ici.queueFamilyIndexCount = 2;
        ici.pQueueFamilyIndices = g_families;
    }
    if (vkCreateImage(g_device, &ici, nullptr, &i.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g_device, i.image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memory_type(req.memoryTypeBits);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = i.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_device, &mai, nullptr, &i.memory) != VK_SUCCESS ||
        vkBindImageMemory(g_device, i.image, i.memory, 0) != VK_SUCCESS || vkCreateImageView(g_device, &vci, nullptr, &i.view) != VK_SUCCESS) {
        drop(i);
        return false;
    }
    return true;
}

void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void copy(VkCommandBuffer cmd, VkImage from, VkImageLayout from_layout, VkImage to, VkImageLayout to_layout, std::uint32_t w, std::uint32_t h) {
    VkImageCopy r{};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {w, h, 1};
    vkCmdCopyImage(cmd, from, from_layout, to, to_layout, 1, &r);
}

bool begin(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkResetCommandBuffer(cmd, 0) == VK_SUCCESS && vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
}

bool wait_value(std::uint64_t value) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g_timeline;
    wi.pValues = &value;
    return vkWaitSemaphores(g_device, &wi, 2000000000ull) == VK_SUCCESS;
}

Resource resource(const Image& i, VkFormat format, std::uint32_t w, std::uint32_t h, bool write) {
    return {i.view, i.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, format, w, h, 0, write};
}

void area(Params& p, const char* what, std::uint32_t w, std::uint32_t h) {
    const std::string s = std::string("DLSSG.") + what + "Subrect";
    p.u32((s + "BaseX").c_str(), 0);
    p.u32((s + "BaseY").c_str(), 0);
    p.u32((s + "Width").c_str(), w);
    p.u32((s + "Height").c_str(), h);
}

// The generation of the picture between the frame before and `f`, into f.made.
// Under ngx_mutex().
unsigned evaluate(Frame& f, const Pair& pair, VkImage hudless, VkImageView hudless_view, bool reset) {
    const FramegenInputs& in = pair.in;
    const std::uint32_t w = g_extent.width, h = g_extent.height;
    Resource back = resource(f.drawn, g_format, w, h, false), out = resource(f.made, g_format, w, h, true);
    Resource hud = resource({hudless, VK_NULL_HANDLE, hudless_view}, g_format, w, h, false);
    Resource depth = resource(pair.depth, VK_FORMAT_R32_SFLOAT, pair.w, pair.h, false);
    Resource motion = resource(pair.motion, VK_FORMAT_R16G16_SFLOAT, pair.w, pair.h, false);
    Params& p = *g_params;
    p.ptr("DLSSG.Backbuffer", &back);
    p.ptr("DLSSG.HUDLess", &hud);
    p.ptr("DLSSG.Depth", &depth);
    p.ptr("DLSSG.MVecs", &motion);
    p.ptr("DLSSG.OutputInterpolated", &out);
    for (const char* n : {"DLSSG.UI", "DLSSG.UIAlpha", "DLSSG.BidirectionalDistortionField", "DLSSG.OutputReal", "DLSSG.OutputDisableInterpolation"})
        p.ptr(n, nullptr);
    p.u32("DLSSG.MultiFrameCount", 1);
    p.u32("DLSSG.MultiFrameIndex", 1);
    // The projection, rows by vectors on their left, depth 0 near and 1 far.
    const float n = std::max(in.near_m, 1e-3f), fa = std::max(in.far_m, n * 2.0f), fov = std::clamp(in.fov_y, 0.05f, 3.0f);
    const float aspect = static_cast<float>(w) / static_cast<float>(h), ys = 1.0f / std::tan(fov * 0.5f), xs = ys / aspect;
    float to_clip[16] = {xs, 0, 0, 0, 0, ys, 0, 0, 0, 0, fa / (fa - n), 1, 0, 0, -n * fa / (fa - n), 0};
    float from_clip[16] = {1 / xs, 0, 0, 0, 0, 1 / ys, 0, 0, 0, 0, 0, -(fa - n) / (n * fa), 0, 0, 1, 1 / n};
    // The motion holds the camera's own (CameraMotionIncluded).
    float same[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    p.ptr("DLSSG.CameraViewToClip", to_clip);
    p.ptr("DLSSG.ClipToCameraView", from_clip);
    for (const char* m : {"DLSSG.ClipToLensClip", "DLSSG.ClipToPrevClip", "DLSSG.PrevClipToClip"}) p.ptr(m, same);
    p.f32("DLSSG.JitterOffsetX", in.jitter_x);
    p.f32("DLSSG.JitterOffsetY", in.jitter_y);
    p.f32("DLSSG.MvecScaleX", in.motion_scale / static_cast<float>(pair.w));
    p.f32("DLSSG.MvecScaleY", in.motion_scale / static_cast<float>(pair.h));
    for (const char* z : {"DLSSG.CameraPinholeOffsetX", "DLSSG.CameraPinholeOffsetY", "DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ",
                          "DLSSG.CameraUpX", "DLSSG.CameraUpZ", "DLSSG.CameraRightY", "DLSSG.CameraRightZ", "DLSSG.CameraFwdX", "DLSSG.CameraFwdY",
                          "DLSSG.MvecInvalidValue"})
        p.f32(z, 0.0f);
    for (const char* o : {"DLSSG.CameraUpY", "DLSSG.CameraRightX", "DLSSG.CameraFwdZ"}) p.f32(o, 1.0f);
    p.f32("DLSSG.CameraNear", n);
    p.f32("DLSSG.CameraFar", fa);
    p.f32("DLSSG.CameraFOV", fov);
    p.f32("DLSSG.CameraAspectRatio", aspect);
    p.f32("DLSSG.MinRelativeLinearDepthObjectSeparation", 40.0f);  // NVIDIA's default
    for (const char* z : {"DLSSG.DepthInverted", "DLSSG.AutomodeOverrideReset", "DLSSG.NotRenderingGameFrames", "DLSSG.OrthoProjection",
                          "DLSSG.MvecDilated", "DLSSG.MenuDetectionEnabled"})
        p.u32(z, 0);
    p.u32("DLSSG.ColorBuffersHDR", g_hdr);
    p.u32("DLSSG.CameraMotionIncluded", 1);
    p.u32("DLSSG.Reset", reset);
    area(p, "MVecs", pair.w, pair.h);
    area(p, "Depth", pair.w, pair.h);
    for (const char* full : {"HUDLess", "InputBackbuffer", "OutputInterpolated"}) area(p, full, w, h);
    return g_ngx.evaluate(f.cmd, g_feature, &p, nullptr);
}

// The showing thread's time, for its line every 600 frames (ms).
struct Spent {
    double generation = 0, image = 0, queue = 0, present = 0, copies = 0;
    unsigned refused = 0, feedback = 0;  // the driver's spacing
    unsigned unready = 0;  // pictures whose copy had not run at their time
} g_spent;
struct Timed {
    explicit Timed(double& to) : to_(to) {}
    ~Timed() { to_ += std::chrono::duration<double, std::milli>(Clock::now() - from_).count(); }
    double& to_;
    const Clock::time_point from_ = Clock::now();
};

// Until `t` to the tenth of a millisecond: asleep to 0.7 ms before it, since a
// sleep ends up to half a millisecond late - twice a frame of 7 that was more
// than the frame had - and awake from there.
void until(Clock::time_point t) {
    const Clock::time_point early = t - std::chrono::microseconds(700);
    if (Clock::now() < early) host_sleep_until(early);
    while (Clock::now() < t) YieldProcessor();
}

// A picture on its way to the display, in two steps, the showing thread's:
// copied into an image of the swapchain as soon as it is there, and presented
// at its time with nothing left for the card to do. Copied at its time, the
// copy ran when the card came to it - behind the game's own work for one
// picture of each two, which so stayed 5.1 and 3.2 ms on the screen in turn
// at 120 frames a second (a monitor's own counter: 196 Hz, not 240).
struct Ready {
    bool on = false;
    std::uint32_t image = 0, at = 0;
};
VkResult copy_ahead(const Image& picture, Ready& ready) {
    const std::uint32_t at = g_show_at;
    Show& s = g_shows[at];
    g_show_at = (g_show_at + 1) % kShows;
    if (s.pending) {
        const Timed timed(g_spent.copies);
        vkWaitForFences(g_device, 1, &s.fence, VK_TRUE, 2000000000ull);
        s.pending = false;
    }
    std::uint32_t idx = 0;
    VkResult r = VK_TIMEOUT;
    while (r == VK_TIMEOUT || r == VK_NOT_READY) {
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (g_quit) return VK_SUCCESS;
        }
        const Timed timed(g_spent.image);
        r = vkAcquireNextImageKHR(g_device, g_swapchain, 100000000ull, s.acquired, VK_NULL_HANDLE, &idx);
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return r;
    if (!begin(s.cmd)) return VK_ERROR_DEVICE_LOST;
    barrier(s.cmd, g_images[idx], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    copy(s.cmd, picture.image, VK_IMAGE_LAYOUT_GENERAL, g_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, g_extent.width, g_extent.height);
    barrier(s.cmd, g_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    vkEndCommandBuffer(s.cmd);
    vkResetFences(g_device, 1, &s.fence);
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &s.acquired;
    si.pWaitDstStageMask = &stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &s.cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &g_drawn_sems[idx];
    {
        const Timed timed(g_spent.queue);
        if (const VkResult q = vkQueueSubmit(g_show_queue, 1, &si, s.fence); q != VK_SUCCESS) return q;
    }
    s.pending = true;
    ready = {true, idx, at};
    return r;
}
VkResult show(const Ready& ready, bool batch = false) {
    if (!ready.on) return VK_SUCCESS;
    if (vkGetFenceStatus(g_device, g_shows[ready.at].fence) == VK_NOT_READY) ++g_spent.unready;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &g_drawn_sems[ready.image];
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_swapchain;
    pi.pImageIndices = &ready.image;
#if defined(VK_NV_present_metering)
    // This one and the next are a frame's two: the driver spaces them evenly.
    VkSetPresentConfigNV meter{VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV};
    meter.numFramesPerBatch = 2;
    if (batch) pi.pNext = &meter;
#endif
    const Timed timed(g_spent.present);
    const VkResult r = vkQueuePresentKHR(g_show_queue, &pi);
#if defined(VK_NV_present_metering)
    if (batch) g_spent.refused += meter.presentConfigFeedback != 0, g_spent.feedback = meter.presentConfigFeedback;
#endif
    g_shown.fetch_add(1, std::memory_order_relaxed);
    return r;
}

// The frames' pictures in turn, on an even grid of half frames
// (host/framegen_clock.h): a generated one once the GPU has it, the game's own
// half a frame after it. A frame's length is the game's: the time between two
// of its frames as they came over how many it made meanwhile (their numbers),
// since the presenter leaves frames out when this thread is late - by the time
// between presents alone each delay here made the next one longer (2026-12-29:
// 148 frames a second shown as 40).
// How a frame's two pictures are spaced: kClock, by this thread's clock alone;
// kDriver, handed over together, the driver spacing them (present metering, as
// NVIDIA's own frame generation does); kBoth, the driver told and the clock
// kept; kSeen, by the clock with each kind's own delay from its present to the
// display's refresh, as seen, taken off. BBHOST_DLSSG_SPACING=0..3, or `turns`:
// one after the other, five seconds each, to compare.
enum Spacing { kClock, kDriver, kBoth, kSeen, kSpacings };
const char* const kSpacingName[kSpacings] = {"clock", "driver", "driver+clock", "as seen"};

void showing() {
    host_thread_set_name("bb-dlssg-show");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    framegen_clock::Clock clock;
    const Clock::time_point zero = Clock::now() - std::chrono::seconds(1);
    const auto seconds = [zero](Clock::time_point t) { return std::chrono::duration<double>(t - zero).count(); };
    const auto point = [zero](double t) { return zero + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(t)); };
    // How evenly the pictures went up: between two, off half a frame (ms).
    double uneven = 0.0, uneven_most = 0.0;
    std::uint64_t pairs = 0;
    Clock::time_point went{};
    const auto up = [&](bool even) {
        const Clock::time_point now = Clock::now();
        if (even && went != Clock::time_point{}) {
            const double off = std::abs(std::chrono::duration<double, std::milli>(now - went).count() - clock.half() * 1e3);
            uneven += off * off;
            uneven_most = std::max(uneven_most, off);
            ++pairs;
        }
        went = now;
    };
    const char* const asked = std::getenv("BBHOST_DLSSG_SPACING");
    const bool turns = asked && !std::strcmp(asked, "turns");
    int spacing = turns ? 0 : asked && asked[0] >= '0' && asked[0] <= '3' ? asked[0] - '0' : g_metering ? kDriver : kSeen;
    // From a picture's present to the refresh that showed it (ms), the
    // generated ones' and the game's: mean and mean distance from it.
    struct Delay {
        double mean = 0.0, off = 0.0;
        void add(double ms) {
            mean += (ms - mean) * (mean == 0.0 ? 1.0 : 0.02);
            off += (std::abs(ms - mean) - off) * 0.02;
        }
    } delay[2];
    int last_kind = -1;
    Clock::time_point last_present{};
    // Before a present: the last picture's refresh has come by now.
    const auto see = [&] {
        const std::int64_t v = host_display_last_refresh_us();
        const auto p = std::chrono::duration_cast<std::chrono::microseconds>(last_present.time_since_epoch()).count();
        if (last_kind >= 0 && v > p && v - p < 8000) delay[last_kind].add(static_cast<double>(v - p) * 1e-3);
    };
    std::uint64_t last_id = 0;
    std::uint64_t late = 0, items = 0;
    double held = 0.0, held_most = 0.0;  // from the present to the game's own picture on its way to the display, ms
    std::uint32_t before = kFrames;  // the frame shown last, its images still read by their copies
    // Whether the next frame's generation has run too: this thread is a whole
    // frame late, not the card.
    const auto behind = [] {
        std::uint64_t next = 0, done = 0;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if (g_queue.empty()) return false;
            next = g_queue.front().value;
        }
        return vkGetSemaphoreCounterValue(g_device, g_timeline, &done) == VK_SUCCESS && done >= next;
    };
    for (;;) {
        Item item;
        {
            std::unique_lock<std::mutex> lk(g_mu);
            g_cv.wait(lk, [] { return g_quit || !g_queue.empty(); });
            if (g_quit) return;
            item = g_queue.front();
            g_queue.pop_front();
        }
        if (before < kFrames) {
            const Timed timed(g_spent.copies);
            for (Show& s : g_shows) {
                if (s.pending) vkWaitForFences(g_device, 1, &s.fence, VK_TRUE, 2000000000ull);
                s.pending = false;
            }
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_frames[before].busy = false;
            }
            g_cv.notify_all();
            before = kFrames;
        }
        const std::uint64_t made = item.id > last_id ? item.id - last_id : 1;
        last_id = item.id;
        clock.came(seconds(item.at), made);
        const double frame_s = clock.frame();
        VkResult r;
        bool waited = false;
        {
            const Timed timed(g_spent.generation);
            std::uint64_t done = 0;
            waited = vkGetSemaphoreCounterValue(g_device, g_timeline, &done) == VK_SUCCESS && done < item.value;
            r = wait_value(item.value) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
        }
        Frame& f = g_frames[item.frame];
        // With the next frame's ready as well, this one's generated picture is
        // left out: the game's own goes up at once.
        if (item.generated && behind()) {
            item.generated = false;
            ++late;
        }
        const auto fine = [](VkResult v) { return v == VK_SUCCESS || v == VK_SUBOPTIMAL_KHR; };
        Ready made_picture, own_picture;
        if (r == VK_SUCCESS && item.generated) {
            const double at = clock.show(seconds(Clock::now()), waited);
            r = copy_ahead(f.made, made_picture);
            const VkResult own = fine(r) ? copy_ahead(f.drawn, own_picture) : r;
            until(point(at));
            up(true);
            see();
            last_kind = 0;
            last_present = Clock::now();
            const VkResult first = show(made_picture, g_metering && own_picture.on && (spacing == kDriver || spacing == kBoth));
            if (own_picture.on && spacing != kDriver) {
                const double by = spacing == kSeen ? std::clamp((delay[0].mean - delay[1].mean) * 1e-3, -clock.half() * 0.4, clock.half() * 0.4) : 0.0;
                until(point(at + clock.half() + by));
            }
            r = !fine(own) ? own : first;
        } else {
            clock.skipped();
            if (r == VK_SUCCESS) r = copy_ahead(f.drawn, own_picture);
        }
        if (own_picture.on) {
            up(item.generated);
            if (!item.generated || spacing != kDriver) see();
            last_kind = item.generated ? 1 : -1;
            last_present = Clock::now();
            const VkResult last = show(own_picture);
            if (fine(r)) r = last;
        }
        if (r != VK_SUCCESS) g_result.store(r, std::memory_order_relaxed);
        before = item.frame;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - item.at).count();
        held += ms;
        held_most = std::max(held_most, ms);
        if (++items % 600 == 0) {
            note("spacing \"%s\": the display %.2f ms off even; to its refresh a generated picture %.2f ms (%.2f off), the game's %.2f (%.2f off); "
                 "the driver refused %u, last answer %u",
                 kSpacingName[spacing], host_display_refresh_off_ms(), delay[0].mean, delay[0].off, delay[1].mean, delay[1].off, g_spent.refused,
                 g_spent.feedback);
            if (turns) spacing = (spacing + 1) % kSpacings, delay[0] = delay[1] = Delay{};
            note("the game's frames held %.2f ms on average (%.1f at most), %llu generated pictures of the last 600 left out as "
                     "late; a frame of %.2f ms; a frame's waits: its generation %.2f, an image of the display's %.2f, submits %.2f, presents %.2f, "
                     "copies %.2f ms; the pictures %.3f ms off even (%.2f at most), %u not copied by their time",
                     held / 600.0, held_most, static_cast<unsigned long long>(late), frame_s * 1e3, g_spent.generation / 600.0, g_spent.image / 600.0,
                     g_spent.queue / 600.0, g_spent.present / 600.0, g_spent.copies / 600.0,
                     pairs ? std::sqrt(uneven / static_cast<double>(pairs)) : 0.0, uneven_most, g_spent.unready);
            uneven = uneven_most = 0.0;
            pairs = 0;
            g_spent = Spent{};
            held = held_most = 0.0;
            late = 0;
        }
    }
}

VkCommandBuffer command_buffer(VkCommandPool pool) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    return vkAllocateCommandBuffers(g_device, &ai, &cmd) == VK_SUCCESS ? cmd : VK_NULL_HANDLE;
}

bool make_feature() {
    std::lock_guard<std::mutex> lk(ngx_mutex());
    const auto t0 = Clock::now();
    if (g_ngx.allocate(&g_params) != kNgxOk || !g_params) return false;
    g_params->u32("CreationNodeMask", 1);
    g_params->u32("VisibilityNodeMask", 1);
    g_params->u32("Width", g_extent.width);
    g_params->u32("Height", g_extent.height);
    g_params->u32("DLSSG.BackbufferFormat", g_format);
    VkCommandBuffer cmd = g_frames[0].cmd;
    if (!begin(cmd)) return false;
    const unsigned r = g_ngx.create(g_device, cmd, kFeatureFrameGeneration, g_params, &g_feature);
    vkEndCommandBuffer(cmd);
    if (r != kNgxOk || !g_feature) {
        host_log("framegen: DLSS: NGX made no frame generation (0x%08x)", r);
        g_feature = nullptr;
        return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(g_eval_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || vkQueueWaitIdle(g_eval_queue) != VK_SUCCESS) return false;
    if (g_make_networks) {
        cuda_done();
        host_log("framegen: DLSS: %u networks made for this RTX 30, %u kept from before, %u failed", g_made.load(), g_kept.load(), g_failed.load());
    }
    host_log("framegen: DLSS: made for %ux%u in %.0f ms", g_extent.width, g_extent.height,
             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return g_failed.load() == 0;
}

}  // namespace

std::mutex& ngx_mutex() {
    static std::mutex mu;
    return mu;
}

void note(const char* fmt, ...) {
    char line[700];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    host_log("framegen: DLSS: %s", line);
    static std::mutex mu;
    static std::FILE* file = nullptr;
    static int lines = 0;
    std::lock_guard<std::mutex> lk(mu);
    if (lines++ >= 500) return;
    if (lines == 1) {
        const std::filesystem::path p = std::filesystem::path(hle_fs_data_root() ? hle_fs_data_root() : ".") / "bbhost" / "framegen.txt";
        file = _wfopen(p.wstring().c_str(), L"w");
    }
    if (!file) return;
    static const Clock::time_point from = Clock::now();
    std::fprintf(file, "%7.1f %s%s\n", std::chrono::duration<double>(Clock::now() - from).count(), line,
                 GetForegroundWindow() && [] {
                     DWORD pid = 0;
                     GetWindowThreadProcessId(GetForegroundWindow(), &pid);
                     return pid == GetCurrentProcessId();
                 }() ? "" : " [not in front]");
    std::fflush(file);
}

bool chosen() { return g_chosen; }
void metering_on() { g_metering = true; }
bool available() { return g_available; }
const char* reason() { return g_available ? "" : g_reason.c_str(); }

void prepare(std::uint32_t vendor) {
    const char* e = std::getenv("BBHOST_FG_BACKEND");  // amd: AMD's on an NVIDIA card too (a test switch)
    g_chosen = vendor == 0x10de && !(e && !std::strcmp(e, "amd"));
    if (!g_chosen) return;
    const std::filesystem::path dll = std::filesystem::path(config_exe_dir()) / "nvngx_dlssg.dll";
    std::error_code ec;
    if (!std::filesystem::exists(dll, ec)) {
        g_reason = "no nvngx_dlssg.dll beside bbhost.exe";
        host_log("framegen: DLSS: %s", g_reason.c_str());
        return;
    }
    // Loaded before NGX does, which then gets this one.
    HMODULE h = LoadLibraryExW(dll.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) {
        g_reason = "nvngx_dlssg.dll did not load (error " + std::to_string(GetLastError()) + ")";
        host_log("framegen: DLSS: %s", g_reason.c_str());
        return;
    }
    const char* off = std::getenv("BBHOST_DLSSG_RTX30");
    int major = 0, minor = 0, d = 0;
    {
        std::lock_guard<std::mutex> lk(g_cuda_mu);
        if (!cuda_load() || g_cuda.device(&d, 0) != 0 || g_cuda.capability(&major, &minor, d) != 0) major = minor = 0;
    }
    if (major == 8 && minor == 6 && !(off && off[0] == '0')) {
        g_make_networks = open_for_ampere(h);
        host_log("framegen: DLSS: an RTX 30 (sm_86): the runtime %s", g_make_networks
                                                                          ? "opened in memory, its networks made for this card from their PTX"
                                                                          : "has another shape than the known one and is left as it is");
    }
    g_reason = "NGX has not been asked yet";
}

PFN_vkGetDeviceProcAddr device_proc_addr(PFN_vkGetDeviceProcAddr next) {
    if (!g_make_networks) return next;
    g_next_gdpa = next;
    return &look_up;
}

void attached(VkDevice) {
    if (!g_chosen || g_reason != "NGX has not been asked yet") return;
    HMODULE core = GetModuleHandleW(L"_nvngx.dll");
    if (!core) core = GetModuleHandleW(L"nvngx.dll");
    if (!core || !look(core, "NVSDK_NGX_VULKAN_GetCapabilityParameters", g_ngx.capabilities) ||
        !look(core, "NVSDK_NGX_VULKAN_AllocateParameters", g_ngx.allocate) || !look(core, "NVSDK_NGX_VULKAN_DestroyParameters", g_ngx.destroy) ||
        !look(core, "NVSDK_NGX_VULKAN_CreateFeature1", g_ngx.create) || !look(core, "NVSDK_NGX_VULKAN_EvaluateFeature", g_ngx.evaluate) ||
        !look(core, "NVSDK_NGX_VULKAN_ReleaseFeature", g_ngx.release)) {
        g_reason = "NGX was not started (no DLSS here?)";
        host_log("framegen: DLSS: %s", g_reason.c_str());
        return;
    }
    std::lock_guard<std::mutex> lk(ngx_mutex());
    Params* p = nullptr;
    int is = 0, why = 0;
    if (g_ngx.capabilities(&p) == kNgxOk && p) {
        p->get("FrameGeneration.Available", &is);
        p->get("FrameGeneration.FeatureInitResult", &why);
        g_ngx.destroy(p);
    }
    g_available = is != 0;
    char line[96];
    std::snprintf(line, sizeof(line), "NGX does not offer frame generation here (0x%08x)", static_cast<unsigned>(why));
    if (!g_available) g_reason = line;
    host_log("framegen: DLSS Frame Generation %s", g_available ? "available" : line);
}

bool create(VkPhysicalDevice phys, VkDevice device, const VkSwapchainCreateInfoKHR& sci, std::uint32_t family, std::uint32_t eval_family,
            std::uint32_t show_family, VkQueue eval_queue, VkQueue show_queue, VkSwapchainKHR* out) {
    if (!g_available || !eval_queue || !show_queue) return false;
    g_phys = phys;
    g_device = device;
    g_eval_queue = eval_queue;
    g_show_queue = show_queue;
    g_families[0] = family;
    g_families[1] = eval_family;
    g_format = sci.imageFormat;
    g_extent = sci.imageExtent;
    g_hdr = sci.imageColorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    if (g_format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        host_log("framegen: DLSS: none on an scRGB swapchain; HDR10 has it");
        return false;
    }
    // As the presenter's own but for two images more: both pictures of a frame
    // are copied ahead of their time. They go up by the clock, so the images
    // are no longer way to the screen.
    VkSwapchainCreateInfoKHR use = sci;
    use.oldSwapchain = VK_NULL_HANDLE;
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, sci.surface, &caps);
    use.minImageCount = std::max(use.minImageCount, caps.maxImageCount ? std::min(use.minImageCount + 2, caps.maxImageCount) : use.minImageCount + 2);
    if (vkCreateSwapchainKHR(device, &use, nullptr, &g_swapchain) != VK_SUCCESS) {
        g_swapchain = VK_NULL_HANDLE;
        return false;
    }
    std::uint32_t n = 0;
    vkGetSwapchainImagesKHR(device, g_swapchain, &n, nullptr);
    g_images.resize(n);
    vkGetSwapchainImagesKHR(device, g_swapchain, &n, g_images.data());
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo tli{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = eval_family;
    bool ok = vkCreateSemaphore(device, &tli, nullptr, &g_timeline) == VK_SUCCESS && vkCreateCommandPool(device, &pci, nullptr, &g_eval_pool) == VK_SUCCESS;
    pci.queueFamilyIndex = show_family;
    ok = ok && vkCreateCommandPool(device, &pci, nullptr, &g_show_pool) == VK_SUCCESS;
    g_value = 0;
    g_drawn_sems.assign(n, VK_NULL_HANDLE);
    for (VkSemaphore& s : g_drawn_sems) ok = ok && vkCreateSemaphore(device, &semi, nullptr, &s) == VK_SUCCESS;
    for (Show& s : g_shows) {
        s = Show{};
        ok = ok && (s.cmd = command_buffer(g_show_pool)) && vkCreateSemaphore(device, &semi, nullptr, &s.acquired) == VK_SUCCESS &&
             vkCreateFence(device, &fi, nullptr, &s.fence) == VK_SUCCESS;
    }
    for (Frame& f : g_frames) {
        f = Frame{};
        ok = ok && (f.cmd = command_buffer(g_eval_pool)) &&
             make(f.drawn, g_format, g_extent.width, g_extent.height, sci.imageUsage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
             make(f.made, g_format, g_extent.width, g_extent.height,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    }
    g_eval_failed = false;
    ok = ok && make_feature();
    g_queue.clear();
    g_quit = false;
    g_show_at = g_pair_at = 0;
    g_result.store(VK_SUCCESS, std::memory_order_relaxed);
    g_shown.store(0, std::memory_order_relaxed);
    if (!ok) {
        host_log("framegen: DLSS: not started; the presenter goes on without frame generation");
        destroy();
        return false;
    }
    g_thread = std::thread(showing);
    *out = g_swapchain;
    host_log("framegen: DLSS: the swapchain is the presenter's own kind, %ux%u, %u images; the generation on a queue of family %u%s, the pictures shown from one of family %u", g_extent.width,
             g_extent.height, n, eval_family, eval_family != family ? ", beside the game's frames" : "", show_family);
    return true;
}

void destroy() {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_quit = true;
    }
    g_cv.notify_all();
    if (g_thread.joinable()) g_thread.join();
    if (!g_device) return;
    if (g_eval_queue) vkQueueWaitIdle(g_eval_queue);
    if (g_show_queue) vkQueueWaitIdle(g_show_queue);
    {
        std::lock_guard<std::mutex> lk(ngx_mutex());
        if (g_feature) g_ngx.release(g_feature);
        if (g_params) g_ngx.destroy(g_params);
        g_feature = nullptr;
        g_params = nullptr;
    }
    for (Frame& f : g_frames) {
        drop(f.drawn);
        drop(f.made);
        f = Frame{};
    }
    for (Pair& p : g_pairs) {
        drop(p.depth);
        drop(p.motion);
        p = Pair{};
    }
    for (Show& s : g_shows) {
        if (s.acquired) vkDestroySemaphore(g_device, s.acquired, nullptr);
        if (s.fence) vkDestroyFence(g_device, s.fence, nullptr);
        s = Show{};
    }
    if (g_swapchain) vkDestroySwapchainKHR(g_device, g_swapchain, nullptr);
    g_swapchain = VK_NULL_HANDLE;
    for (VkSemaphore s : g_drawn_sems)
        if (s) vkDestroySemaphore(g_device, s, nullptr);
    g_drawn_sems.clear();
    g_images.clear();
    if (g_eval_pool) vkDestroyCommandPool(g_device, g_eval_pool, nullptr);
    if (g_show_pool) vkDestroyCommandPool(g_device, g_show_pool, nullptr);
    if (g_timeline) vkDestroySemaphore(g_device, g_timeline, nullptr);
    g_eval_pool = g_show_pool = VK_NULL_HANDLE;
    g_timeline = VK_NULL_HANDLE;
    g_queue.clear();
}

VkResult get_images(std::uint32_t* count, VkImage* images) {
    if (images)
        for (std::uint32_t i = 0; i < std::min(*count, kFrames); ++i) images[i] = g_frames[i].drawn.image;
    *count = kFrames;
    return VK_SUCCESS;
}

VkResult acquire(std::uint64_t timeout_ns, VkSemaphore sem, VkFence fence, std::uint32_t* index) {
    if (const int r = g_result.load(std::memory_order_relaxed); r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR)
        return VK_ERROR_OUT_OF_DATE_KHR;
    std::uint32_t at = kFrames;
    {
        std::unique_lock<std::mutex> lk(g_mu);
        g_cv.wait_for(lk, std::chrono::nanoseconds(timeout_ns), [&] {
            for (at = 0; at < kFrames; ++at)
                if (!g_frames[at].busy) return true;
            return false;
        });
        if (at >= kFrames) return VK_TIMEOUT;
        g_frames[at].busy = true;
    }
    *index = at;
    const bool suboptimal = g_result.exchange(VK_SUCCESS, std::memory_order_relaxed) == VK_SUBOPTIMAL_KHR;
    if (!sem && !fence) return suboptimal ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;  // free already: its copies have run
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.signalSemaphoreCount = sem ? 1 : 0;
    si.pSignalSemaphores = &sem;
    if (const VkResult r = vkQueueSubmit(g_eval_queue, 1, &si, fence); r != VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_mu);
        g_frames[at].busy = false;
        return r;
    }
    return suboptimal ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
}

void set_hdr_metadata(const VkHdrMetadataEXT* metadata) {
    if (const auto set = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(vkGetDeviceProcAddr(g_device, "vkSetHdrMetadataEXT")); set && g_swapchain)
        set(g_device, 1, &g_swapchain, metadata);
}

bool record_inputs(VkCommandBuffer cmd, const FramegenInputs& in) {
    const std::uint32_t next = (g_pair_at + 1) % kInputs;
    Pair& p = g_pairs[next];
    if (p.w != in.render_w || p.h != in.render_h) {
        // Its last generation ran long ago: kInputs is more than the frames under way.
        if (g_value) wait_value(g_value);
        drop(p.depth);
        drop(p.motion);
        constexpr VkImageUsageFlags kUse = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        p.w = p.h = 0;
        if (!make(p.depth, VK_FORMAT_R32_SFLOAT, in.render_w, in.render_h, kUse) || !make(p.motion, VK_FORMAT_R16G16_SFLOAT, in.render_w, in.render_h, kUse))
            return false;
        p.w = in.render_w;
        p.h = in.render_h;
    }
    p.in = in;
    barrier(cmd, in.depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    barrier(cmd, in.motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    barrier(cmd, p.depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    barrier(cmd, p.motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    copy(cmd, in.depth, VK_IMAGE_LAYOUT_GENERAL, p.depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, p.w, p.h);
    copy(cmd, in.motion, VK_IMAGE_LAYOUT_GENERAL, p.motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, p.w, p.h);
    barrier(cmd, p.depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cmd, p.motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    g_pair_at = next;
    return true;
}

VkResult present(const VkPresentInfoKHR* info, std::uint64_t id, bool generate, bool reset, VkImage hudless, VkImageView hudless_view) {
    const std::uint32_t at = *info->pImageIndices;
    Frame& f = g_frames[at];
    generate = generate && !g_eval_failed && hudless && hudless_view;
    if (!begin(f.cmd)) return VK_ERROR_DEVICE_LOST;
    constexpr VkImageLayout kRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (generate) {
        barrier(f.cmd, f.drawn.image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, kRead);
        barrier(f.cmd, hudless, VK_IMAGE_LAYOUT_GENERAL, kRead);
        barrier(f.cmd, f.made.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        unsigned r;
        {
            std::lock_guard<std::mutex> lk(ngx_mutex());
            r = evaluate(f, g_pairs[g_pair_at], hudless, hudless_view, reset);
        }
        if (r != kNgxOk) {
            g_eval_failed = true;
            generate = false;
            host_log("framegen: DLSS: a generation failed (0x%08x): the game's frames alone until the swapchain is made again", r);
        }
        barrier(f.cmd, f.made.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        barrier(f.cmd, f.drawn.image, kRead, VK_IMAGE_LAYOUT_GENERAL);
    } else {
        barrier(f.cmd, f.drawn.image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_GENERAL);
    }
    vkEndCommandBuffer(f.cmd);
    f.value = ++g_value;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &f.value;
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ti};
    si.waitSemaphoreCount = std::min(info->waitSemaphoreCount, 1u);
    si.pWaitSemaphores = info->pWaitSemaphores;
    si.pWaitDstStageMask = &stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &g_timeline;
    if (const VkResult r = vkQueueSubmit(g_eval_queue, 1, &si, VK_NULL_HANDLE); r != VK_SUCCESS) return r;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_queue.push_back({at, f.value, generate, id, Clock::now()});
    }
    g_cv.notify_all();
    const int r = g_result.load(std::memory_order_relaxed);
    return static_cast<VkResult>(r);
}

std::uint64_t shown() { return g_shown.load(std::memory_order_relaxed); }

}  // namespace dlssg

#else  // Windows alone

namespace dlssg {
void prepare(std::uint32_t) {}
PFN_vkGetDeviceProcAddr device_proc_addr(PFN_vkGetDeviceProcAddr next) { return next; }
void attached(VkDevice) {}
bool chosen() { return false; }
bool available() { return false; }
const char* reason() { return "Windows alone"; }
std::mutex& ngx_mutex() {
    static std::mutex mu;
    return mu;
}
bool create(VkPhysicalDevice, VkDevice, const VkSwapchainCreateInfoKHR&, std::uint32_t, std::uint32_t, std::uint32_t, VkQueue, VkQueue, VkSwapchainKHR*) {
    return false;
}
void destroy() {}
VkResult get_images(std::uint32_t*, VkImage*) { return VK_ERROR_UNKNOWN; }
VkResult acquire(std::uint64_t, VkSemaphore, VkFence, std::uint32_t*) { return VK_ERROR_UNKNOWN; }
void set_hdr_metadata(const VkHdrMetadataEXT*) {}
bool record_inputs(VkCommandBuffer, const FramegenInputs&) { return false; }
VkResult present(const VkPresentInfoKHR*, std::uint64_t, bool, bool, VkImage, VkImageView) { return VK_ERROR_UNKNOWN; }
std::uint64_t shown() { return 0; }
void note(const char*, ...) {}
void metering_on() {}
}  // namespace dlssg

#endif
