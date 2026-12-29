#pragma once

// NVIDIA DLSS Frame Generation in Vulkan, behind the presenter: what
// host/framegen.cpp runs on an NVIDIA card in place of AMD's.
//
// NVIDIA's own runtime makes the frame (nvngx_dlssg.dll beside bbhost.exe,
// through the NGX the upscaler's bridge starts): one picture half way between
// two of the game's, from the frame, the picture before its HUD, the depth and
// the motion. Everything stays in Vulkan, and the pictures go to the screen
// through a swapchain made as the presenter makes its own without frame
// generation - same create info, same mode, vkQueuePresentKHR for every
// picture - so what the display does with it (G-Sync, FreeSync) is the same,
// at twice the pictures.
//
// The presenter draws into images of ours. A present hands one over: the
// generation goes to a queue of its own, and a thread of ours shows the
// generated picture once the GPU has it and the game's half a frame later.
//
// GeForce RTX 30: the runtime names Ada (RTX 40) as the least it runs on, and
// carries its networks for Ada in PTX, NVIDIA's portable assembly, beside
// Ada's machine code. On an RTX 30 the least is told as Ampere, in this
// process's memory alone, and each network is made for this card from that
// PTX by the driver's own compiler as the runtime hands it to Vulkan (kept in
// <data>/bbhost/dlssg-sm86). No file of NVIDIA's is changed. The way is that
// of dashdogy's MFG-Unlocker and ProfessorTee's dlssg-sm86-linux, both MIT;
// none of their code is here. BBHOST_DLSSG_RTX30=0: left as NVIDIA ships it.

#include "host/framegen.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>

namespace dlssg {

// Before the upscaler's bridge starts NGX on the device: the runtime loaded
// and, on an RTX 30, opened. `vendor`: the card's PCI vendor.
void prepare(std::uint32_t vendor);
// The device's look-up to hand to the bridge, `next` with the runtime's
// networks seen as they are made (an RTX 30's); `next` itself otherwise.
PFN_vkGetDeviceProcAddr device_proc_addr(PFN_vkGetDeviceProcAddr next);
// The device has VK_NV_present_metering on.
void metering_on();
// After the bridge has attached: whether NGX offers the feature here.
void attached(VkDevice device);
// An NVIDIA card: frame generation is DLSS's or none (never AMD's in its place).
bool chosen();
// NGX offers it on this card.
bool available();
// Why not, for the menu and the log; "" while it is.
const char* reason();

// NGX takes one call at a time: held around the bridge's and ours.
std::mutex& ngx_mutex();

bool create(VkPhysicalDevice phys, VkDevice device, const VkSwapchainCreateInfoKHR& sci, std::uint32_t family, std::uint32_t eval_family,
            std::uint32_t show_family, VkQueue eval_queue, VkQueue show_queue, VkSwapchainKHR* out);
void destroy();
VkResult get_images(std::uint32_t* count, VkImage* images);
VkResult acquire(std::uint64_t timeout_ns, VkSemaphore sem, VkFence fence, std::uint32_t* index);
void set_hdr_metadata(const VkHdrMetadataEXT* metadata);
// The frame's depth and motion copied for its generation, in the presenter's
// commands on the game's queue: the renderer writes its own again.
bool record_inputs(VkCommandBuffer cmd, const FramegenInputs& in);
// `id`: the game's frame, counted up by one a frame. `generate`: record_inputs ran for this frame and `hudless` (GENERAL, the
// swapchain's size and format) is its picture before the HUD.
VkResult present(const VkPresentInfoKHR* info, std::uint64_t id, bool generate, bool reset, VkImage hudless, VkImageView hudless_view);
// Pictures handed to the display since the swapchain was made.
std::uint64_t shown();
// A line of its figures: in the log, and in <data>/bbhost/framegen.txt, this
// run's alone, since a player's log is off. A few a minute, 500 at most.
void note(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

}  // namespace dlssg
