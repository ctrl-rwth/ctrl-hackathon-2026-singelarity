#include <cstdlib>
// gmgrab: stream a Percipio GM461 (camport4 SDK, GenICam API) to stdout for tools/gm461/gm461.py.
//
//   gmgrab [--ip IP] [--sources Depth,Texture] [--frames N]
//
// stdout: records "GMR1" | u32 kind | u32 length | payload
//   kind 0: JSON calibration per enabled source (IntrinsicWidth/Height, Intrinsic, Intrinsic2, Rotation,
//           Extrinsic, Distortion as float64 lists) and DepthScaleUnit
//   kind 1: one image: u32 componentID, i32 width, i32 height, u32 pixelFormat, u64 timestamp_us, then raw bytes
// stderr: human-readable progress. Stops on SIGINT/SIGTERM or after N frames.
#include <TYApi.h>
#include <TYParameter.h>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sstream>

static volatile bool stop_now = false;
static void on_signal(int) { stop_now = true; }

#define CHECK(x) do { TY_STATUS s_ = (x); if (s_ != TY_STATUS_OK) { \
    fprintf(stderr, "gmgrab: %s failed: %d\n", #x, s_); return 1; } } while (0)

static void emit(uint32_t kind, const void* a, uint32_t na, const void* b = nullptr, uint32_t nb = 0) {
    uint32_t len = na + nb;
    fwrite("GMR1", 1, 4, stdout); fwrite(&kind, 4, 1, stdout); fwrite(&len, 4, 1, stdout);
    if (na) fwrite(a, 1, na, stdout);
    if (nb) fwrite(b, 1, nb, stdout);
    fflush(stdout);
}

static std::string doubles_json(TY_DEV_HANDLE dev, const char* feat) {
    uint32_t size = 0;
    if (TYByteArrayGetSize(dev, feat, &size) != TY_STATUS_OK || size == 0) return "null";
    std::vector<uint8_t> buf(size);
    if (TYByteArrayGetValue(dev, feat, buf.data(), size) != TY_STATUS_OK) return "null";
    std::ostringstream out; out.precision(17); out << "[";
    const double* d = reinterpret_cast<const double*>(buf.data());
    for (uint32_t i = 0; i < size / 8; i++) out << (i ? "," : "") << d[i];
    out << "]";
    return out.str();
}

int main(int argc, char** argv) {
    std::string ip, sources = "Depth,Texture";
    long frames = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ip") && i + 1 < argc) ip = argv[++i];
        else if (!strcmp(argv[i], "--sources") && i + 1 < argc) sources = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atol(argv[++i]);
    }
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    CHECK(TYInitLib());
    CHECK(TYUpdateInterfaceList());
    uint32_t n = 0;
    CHECK(TYGetInterfaceNumber(&n));
    std::vector<TY_INTERFACE_INFO> ifaces(n);
    if (n) CHECK(TYGetInterfaceList(ifaces.data(), n, &n));
    TY_INTERFACE_HANDLE hIface = nullptr; TY_DEV_HANDLE hDev = nullptr;
    TY_DEVICE_BASE_INFO chosen{};
    bool found = false;
    for (uint32_t i = 0; i < n && !found; i++) {
        TY_INTERFACE_HANDLE h;
        if (TYOpenInterface(ifaces[i].id, &h) != TY_STATUS_OK) continue;
        TYUpdateDeviceList(h);
        uint32_t m = 0; TYGetDeviceNumber(h, &m);
        std::vector<TY_DEVICE_BASE_INFO> devs(m);
        if (m) TYGetDeviceList(h, devs.data(), m, &m);
        for (uint32_t j = 0; j < m; j++) {
            bool net = TYIsNetworkInterface(devs[j].iface.type);
            fprintf(stderr, "gmgrab: found %s %s on %s%s%s\n", devs[j].modelName, devs[j].id, ifaces[i].name,
                    net ? " ip " : "", net ? devs[j].netInfo.ip : "");
            if (!found && (ip.empty() || (net && ip == devs[j].netInfo.ip)) && strcmp(devs[j].modelName, "InvalidNetCam")) {
                chosen = devs[j]; hIface = h; found = true;
            }
        }
        if (!found) TYCloseInterface(h);
    }
    if (!found) { fprintf(stderr, "gmgrab: no camera found\n"); return 2; }
    CHECK(TYOpenDevice(hIface, chosen.id, &hDev));
    fprintf(stderr, "gmgrab: opened %s %s\n", chosen.modelName, chosen.id);

    std::ostringstream calib; calib.precision(17);
    calib << "{\"model\":\"" << chosen.modelName << "\",\"serial\":\"" << chosen.id << "\"";
    double scale = 1.0;
    if (TYFloatGetValue(hDev, "DepthScaleUnit", &scale) == TY_STATUS_OK) calib << ",\"DepthScaleUnit\":" << scale;
    calib << ",\"sources\":{";
    std::stringstream list(sources); std::string src; bool first = true;
    while (std::getline(list, src, ',')) {
        if (TYEnumSetString(hDev, "SourceSelector", src.c_str()) != TY_STATUS_OK) {
            fprintf(stderr, "gmgrab: no source %s\n", src.c_str()); continue;
        }
        CHECK(TYBooleanSetValue(hDev, "ComponentEnable", true));
        char fmt[64] = "?"; TYEnumGetString(hDev, "PixelFormat", fmt, sizeof(fmt));
        int64_t w = 0, h = 0; TYIntegerGetValue(hDev, "IntrinsicWidth", &w); TYIntegerGetValue(hDev, "IntrinsicHeight", &h);
        fprintf(stderr, "gmgrab: enabled %s, pixel format %s\n", src.c_str(), fmt);
        if (src == "Texture") {          // colour exposure: GM461_EXPOSURE=auto (default) or a time in microseconds
            const char* want = getenv("GM461_EXPOSURE");
            std::string mode = want ? want : "auto";
            if (mode == "auto") {
                TYBooleanSetValue(hDev, "ExposureAuto", true);
            } else {
                TYBooleanSetValue(hDev, "ExposureAuto", false);
                TYFloatSetValue(hDev, "ExposureTime", atof(mode.c_str()));
            }
            bool on = false; double t = -1; TYBooleanGetValue(hDev, "ExposureAuto", &on); TYFloatGetValue(hDev, "ExposureTime", &t);
            fprintf(stderr, "gmgrab: Texture ExposureAuto %d, ExposureTime %.0f\n", (int)on, t);
        }
        calib << (first ? "" : ",") << "\"" << src << "\":{\"PixelFormat\":\"" << fmt << "\",\"IntrinsicWidth\":" << w
              << ",\"IntrinsicHeight\":" << h;
        for (const char* f : {"Intrinsic", "Intrinsic2", "Rotation", "Extrinsic", "Distortion"})
            calib << ",\"" << f << "\":" << doubles_json(hDev, f);
        calib << "}";
        first = false;
    }
    calib << "}}";
    std::string c = calib.str();
    emit(0, c.data(), (uint32_t)c.size());

    uint32_t size = 0;
    CHECK(TYGetFrameBufferSize(hDev, &size));
    std::vector<std::vector<uint8_t>> bufs(3, std::vector<uint8_t>(size));
    for (auto& b : bufs) CHECK(TYEnqueueBuffer(hDev, b.data(), size));
    CHECK(TYStartCapture(hDev));
    long got = 0;
    while (!stop_now && (frames < 0 || got < frames)) {
        TY_FRAME_DATA frame;
        if (TYFetchFrame(hDev, &frame, 2000) != TY_STATUS_OK) continue;
        for (int i = 0; i < frame.validCount; i++) {
            const TY_IMAGE_DATA& im = frame.image[i];
            if (!im.buffer || im.size <= 0) continue;
            struct { uint32_t comp; int32_t w, h; uint32_t fmt; uint64_t ts; } head =
                {(uint32_t)im.componentID, im.width, im.height, (uint32_t)im.pixelFormat, im.timestamp};
            emit(1, &head, sizeof(head), im.buffer, (uint32_t)im.size);
        }
        TYEnqueueBuffer(hDev, frame.userBuffer, frame.bufferSize);
        got++;
    }
    TYStopCapture(hDev);
    TYClearBufferQueue(hDev);
    TYCloseDevice(hDev);
    TYCloseInterface(hIface);
    TYDeinitLib();
    fprintf(stderr, "gmgrab: %ld frames\n", got);
    return 0;
}
