#pragma once

// The presenter's one pass over the swapchain image (host/window.cpp). The
// game's display image is drawn into the picture's rectangle - a full-screen
// triangle sampling it, which is what vkCmdBlitImage does with a linear filter
// - and the host overlay (the FPS counter, the pointer, the text box, F10's
// screen) and the plugin menu (F9) go into the same rendering. The bars beside
// a picture of another shape are the rendering's clear.
//
// What it replaces, per presented frame: a transfer-layout change, a clear of
// the whole image when there are bars, the blit, and - with anything on the
// overlay - a second layout change and a second rendering that loaded the
// image the blit had just stored. Now: one layout change in, one rendering,
// one out. A magnified picture (FSR 1, host/fsr.cpp) keeps its compute passes.

#include <vulkan/vulkan.h>

#include <cstdint>

// Presenter-owned, for the swapchain's format; safe to call repeatedly.
bool present_pass_init(VkDevice device, VkPhysicalDevice phys, VkFormat colour_format);
void present_pass_shutdown(VkDevice device);
bool present_pass_ready();

// The game's display image and the region of it shown.
struct PresentSource {
    VkImage image = VK_NULL_HANDLE;  // in GENERAL, written by earlier submissions on the renderer's queue
    VkFormat format = VK_FORMAT_UNDEFINED;
    // Native+ HDR: the game's format of a display buffer drawn as a 16-bit chain image
    // (host/nativeplus.h); UNDEFINED otherwise.
    VkFormat guest = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0;  // the image's size
    std::uint32_t x = 0, y = 0, w = 0, h = 0;  // the region
};

// The Gamma setting's curve: what the picture's values, 0 to 1, are raised to.
// The game's picture goes out as it is, and a display shows it by its own
// gamma: a monitor's 2.2 has lighter shadows than a television's 2.4, which the
// game was made on. At 2.4 each value goes to the 2.4 / 2.2, which is what the
// television shows on the monitor; black and white stay. 1: as it is. The
// overlay and the menus are drawn after it, and a Native+ HDR frame has its own
// grading: neither has it.
float present_pass_power();

// Records the layout change of `dst` (from UNDEFINED, ordered after
// COLOR_ATTACHMENT_OUTPUT, the stage the acquire is waited at), begins a
// rendering over `dst_view` that clears to `clear` unless `shown` covers the
// whole image, and draws `src` (null: nothing, the clear is the frame) into
// `shown`. The rendering stays open for the overlay and the menu; end it with
// present_pass_end. False, with nothing recorded, when the pass cannot sample
// the source (the caller blits instead). Call after the slot's fence
// (host/present_slots.h): its last view of the source and its descriptor are
// reused here.
bool present_pass_begin(VkCommandBuffer cmd, VkImage dst, VkImageView dst_view, VkExtent2D extent, VkRect2D shown,
                        const PresentSource* src, const float clear[4]);
// The frame's HUD-less picture for frame generation, by the same curve: `src`
// into `shown` of `dst_view`, black around it, in a rendering of its own. The
// generation takes what differs between the two for the HUD: with the curve on
// the frame alone that was the whole picture. `dst` is in
// COLOR_ATTACHMENT_OPTIMAL and stays there (framegen_frame_begin, _end). Once a
// slot; false with nothing recorded.
bool present_pass_hudless(VkCommandBuffer cmd, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource& src);
// Ends the rendering and moves `dst` to PRESENT_SRC_KHR.
void present_pass_end(VkCommandBuffer cmd, VkImage dst);
