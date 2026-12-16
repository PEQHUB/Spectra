#ifndef R2_PRESENT_H
#define R2_PRESENT_H
/*
 * Presentation contract - the ONLY place a GPU-resource handle may cross the JNI
 * boundary. Opaque OS handles only; never a raw VkImage/VkDevice.
 *
 * The product path owns presentation in Minecraft's normal HWND through native
 * VkSurfaceKHR/swapchain/acquire/present. NOTHING here is required for that path.
 * This struct is reserved for spike-gated external image/semaphore export
 * research and must not be used to reintroduce route0, Java pixels, or Mojang
 * final-present fallback.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum R2HandleType {
    R2_HANDLE_OPAQUE_WIN32 = 0
} R2HandleType;

typedef enum R2ConsumerBackend {
    R2_CONSUMER_UNKNOWN = 0,
    R2_CONSUMER_OPENGL  = 1,
    R2_CONSUMER_VULKAN  = 2
} R2ConsumerBackend;

/* Describes a native-produced image shared with an explicit interop consumer. */
typedef struct R2PresentationImageExport {
    uint64_t memoryHandleOpaque;            /* OS handle; ownership transfers on export   */
    uint64_t readySemaphoreHandleOpaque;    /* signaled when the image is ready to sample */
    uint64_t completeSemaphoreHandleOpaque; /* signaled by consumer when done             */
    uint64_t memorySize;
    uint64_t presentGeneration;
    uint32_t handleType;                    /* R2HandleType                               */
    uint32_t width;
    uint32_t height;
    uint32_t format;                        /* VkFormat value                             */
    uint32_t tiling;                        /* VkImageTiling value                        */
    uint32_t usage;                         /* VkImageUsageFlags                          */
    uint32_t expectedConsumerBackend;        /* R2ConsumerBackend                          */
    uint32_t _pad;
    uint8_t  producerDeviceUUID[16];
    uint8_t  producerDriverUUID[16];
    uint8_t  producerLUID[8];
} R2PresentationImageExport;

#ifdef __cplusplus
} /* extern "C" */
/* 5*u64 (40) + 8*u32 (32) + deviceUUID[16] + driverUUID[16] + LUID[8] (40) = 112. */
static_assert(sizeof(R2PresentationImageExport) == 112,
              "R2PresentationImageExport layout drift");
#endif

#endif /* R2_PRESENT_H */
