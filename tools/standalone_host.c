/*
 * standalone_host.c — drive the CR-Scan Ferret with lib_orbbec_scan.dll and
 * nothing else. No CrealityScan, no Unity, no Python.
 *
 * Everything here mirrors what was recovered from the app:
 *   - context/session/scan creation and the accepted mode config
 *   - device/data/process listeners are { int (*fn)(...); void *ctx; }
 *   - the data message is a descriptor whose +0x8 is a tagged payload
 *     (image or frame); frame_get_frame_id tells them apart
 *   - the model cloud is delivered as per-frame deltas, so we accumulate
 *
 * Build (MSVC):
 *     cl /O2 /std:c11 standalone_host.c
 * Build (MinGW):
 *     gcc -O2 -o standalone_host.exe standalone_host.c
 *
 * Run:
 *     standalone_host.exe [seconds] [out.ply] [--drain inline|queue|none]
 *
 * The DLL is loaded from the CrealityScan install by default; override with
 * the SCAN_DLL environment variable.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <conio.h>
#include <signal.h>
#include <stdarg.h>
#include <setjmp.h>
#include <objbase.h>

/* ------------------------------------------------------------------ types */

typedef int32_t OBScanStatus;
#define OB_OK 0

typedef struct { const char *input_algo_dir, *sdk_log_dir, *scan_log_dir,
                 *perf_dir, *gpu_dir; } ContextConfig;

typedef struct { const char *output_dir, *name; int is_import_mesh_file; } SessionConfig;

typedef struct {
    int post_texture, frame_rate, projection, scan_mode, accuracy, fuse_mode,
        scan_fov, object_material;
    double voxel_size;
    int light_type, scan_type;
    double detail_voxel_size;
} ModeConfig;

typedef struct { ModeConfig mode; const char *name; } ScanConfig;

typedef struct { int32_t compute_speed; float voxel_size; float credible_ratio;
                 int32_t remove_markers; int32_t export_format; } OptConfig;

typedef struct { uint32_t unique_id; uint16_t camera_pid; uint16_t pad;
                 int32_t scanned_frame_num; int32_t post_step;
                 void *depth_range; void *voxel_range;
                 uint8_t need_re_opt, registration_state, adjust_credible,
                         super_detail_state, marker_reg_state, have_laser,
                         have_marker_fw, opt_fast, support_continue;
                 uint8_t pad2[7]; } ScanInfo;

typedef struct { uint32_t num_points; void *points, *normals, *colors; } ColorClouds;
typedef struct { uint32_t num_points; void *points, *normals; } PointClouds;
/* OBScanImageData: ptr, u16 w, u16 h, u16 stride, pad, int format */
typedef struct { void *data; uint16_t w, h, stride, pad; int32_t format; } ImageData;
typedef struct { uint32_t num_vertices; void *vertices, *normals;
                 uint32_t num_triangles; void *triangles; } TriangleMesh;
typedef struct { uint32_t *idx; int idx_num; } ScanIndexs;
typedef struct { int32_t state; int32_t value; } DistAdvice;typedef struct { int method; ScanIndexs holes; } FillHoleParams;
typedef struct { int32_t compute_speed; uint8_t is_closed; uint8_t pad[3];
                 int32_t fill_hole_threshold; float small_components_threshold;
                 int32_t smooth_level; int32_t boundary_smooth_level;
                 int32_t spikes_smooth_level; int32_t final_triangle_num;
                 int32_t export_format; } MeshConfig;
#define FILL_METHOD_TANGENT 342885633
#define MESH_EDIT_FILL_HOLE 342885888
#define EDIT_OBJ_MESHLIZATION 0

/* listener object: the SDK dereferences +8, so both fields are required */
typedef int (*ListenerFn)(void *, void *, void *, void *);
typedef struct { ListenerFn fn; void *ctx; } Listener;

/* ------------------------------------------------------------------- API */

typedef struct {
    void *dll;
    OBScanStatus (*context_create)(void **out, ContextConfig *cfg);
    OBScanStatus (*context_destroy)(void **ctx);
    OBScanStatus (*get_device_management)(void *ctx, void **out);
    OBScanStatus (*create_session)(void *ctx, SessionConfig *cfg, void **out);
    OBScanStatus (*add_device_listener)(void *dev, Listener *l);
    OBScanStatus (*add_data_listener)(void *ctx, Listener *l);
    OBScanStatus (*add_process_listener)(void *ctx, Listener *l);
    OBScanStatus (*mode_init)(ModeConfig *cfg);
    OBScanStatus (*create_scan)(void *sess, ScanConfig *cfg, void **out);
    OBScanStatus (*config_depth_range)(void *scan, int lo, int hi);
    OBScanStatus (*preview)(void *scan, void *progress, void *status);
    OBScanStatus (*start)(void *scan);
    OBScanStatus (*pause)(void *scan, int stop_stream);
    OBScanStatus (*stop)(void *scan, void *progress, void *status, int block);
    OBScanStatus (*get_cloud)(void *scan, ColorClouds *out, void *bbox,
                              uint32_t *real_num);
    OBScanStatus (*release_cloud)(void *scan);
    OBScanStatus (*image_release)(void *img);
    OBScanStatus (*frame_id)(void *frame, int *out);
    OBScanStatus (*frame_cloud)(void *frame, void **out);
    OBScanStatus (*frame_update)(void *frame, int *out);
    OBScanStatus (*frame_release)(void *frame);
    OBScanStatus (*frame_pose)(void *frame, void **out);
    OBScanStatus (*frame_track)(void *frame, int *out);
    OBScanStatus (*get_info)(void *scan, ScanInfo *out);
    OBScanStatus (*get_default_opt)(void *scan, OptConfig *out);
    OBScanStatus (*optimize)(void *scan, void *progress, OptConfig *cfg,
                             void *status);
    OBScanStatus (*get_opt_mesh)(void *scan, TriangleMesh *out);
    OBScanStatus (*get_pose)(void *scan, void *out);
    OBScanStatus (*get_reg_pose)(void *scan, void *out);
    OBScanStatus (*cfg_depth)(void *scan, int lo, int hi);
    OBScanStatus (*cfg_ir_exp)(void *scan, int v);
    OBScanStatus (*cfg_color_exp)(void *scan, int v);
    OBScanStatus (*cfg_laser)(void *scan, int v);
    OBScanStatus (*cfg_light)(void *scan, int v);
    OBScanStatus (*cfg_fill)(void *scan, int on);
    OBScanStatus (*cfg_super)(void *scan, int on);
    OBScanStatus (*get_mode)(void *scan, ModeConfig *out);
    OBScanStatus (*reconfig_mode)(void *scan, ModeConfig *cfg);
    OBScanStatus (*marker_opt)(void *scan, void *progress, void *status);
    OBScanStatus (*frame_markers)(void *frame, void *out);
    OBScanStatus (*scan_markers)(void *scan, void *out);
    OBScanStatus (*raw_cloud)(void *scan, void *out);
    OBScanStatus (*set_markers_vis)(void *scan, int visible);
    OBScanStatus (*get_markers_vis)(void *scan, int *visible);
    OBScanStatus (*img_display)(void *img, void **out);
    OBScanStatus (*create_edit)(void *sess, void **out, int obj, void *prog, void *status);
    OBScanStatus (*find_holes)(void *edit, void *prog, void *status);
    OBScanStatus (*get_holes_num)(void *edit, int *n);
    OBScanStatus (*fill_holes)(void *edit, void *prog, void *params, void *status);
    OBScanStatus (*get_edited)(void *edit, int type, TriangleMesh *mesh, TriangleMesh *hole);
    OBScanStatus (*confirm_edit)(void *edit, int type, int confirm);
    OBScanStatus (*destroy_edit)(void **edit);
    OBScanStatus (*mesh_default_cfg)(void *sess, MeshConfig *out);
    OBScanStatus (*meshlize)(void *sess, void *prog, MeshConfig *cfg, void *status,
                             ScanIndexs *ids);
    OBScanStatus (*mesh_get)(void *sess, int obj, TriangleMesh *out);
    OBScanStatus (*img_advice)(void *img, void *out);
} Api;

static Api api;
static Listener dev_listener, data_listener, proc_listener;

static int g_drain_inline = 1;   /* consume inside the notification */
static int g_drain_queue = 0;    /* hand frames to the consumer thread */

static void *load_sym(const char *name) {
    void *p = (void *)GetProcAddress((HMODULE)api.dll, name);
    if (!p) fprintf(stderr, "missing export: %s\n", name);
    return p;
}

static int api_load(void) {
    const char *path = getenv("SCAN_DLL");
    if (!path) path = "C:\\Program Files\\CrealityScan\\CrealityScan_Data\\"
                      "Plugins\\x86_64\\lib_orbbec_scan.dll";

    /* the plugin dir must be searched for OrbbecSDK/GPL dependencies */
    char dir[MAX_PATH];
    snprintf(dir, sizeof dir, "%s", path);
    for (int i = (int)strlen(dir) - 1; i > 0; i--) {
        if (dir[i] == '\\' || dir[i] == '/') { dir[i] = 0; break; }
    }
    SetDllDirectoryA(dir);

    api.dll = (void *)LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!api.dll) {
        fprintf(stderr, "LoadLibrary failed (%lu): %s\n",
                (unsigned long)GetLastError(), path);
        return 0;
    }

    api.context_create        = load_sym("obscan_context_create");
    api.context_destroy       = load_sym("obscan_context_destroy");
    api.get_device_management = load_sym("obscan_context_get_device_management");
    api.create_session        = load_sym("obscan_context_create_session");
    api.add_device_listener   = load_sym("obscan_device_management_add_device_msg_listener");
    api.add_data_listener     = load_sym("obscan_context_add_data_msg_listener");
    api.add_process_listener  = load_sym("obscan_context_add_process_msg_listener");
    api.mode_init             = load_sym("obscan_mode_config_init");
    api.create_scan           = load_sym("obscan_session_create_scan");
    api.config_depth_range    = load_sym("obscan_scan_config_depth_range");
    api.preview               = load_sym("obscan_scan_preview");
    api.start                 = load_sym("obscan_scan_start");
    api.pause                 = load_sym("obscan_scan_pause");
    api.stop                  = load_sym("obscan_scan_stop");
    api.get_cloud             = load_sym("obscan_scan_get_model_point_color_clouds");
    api.release_cloud         = load_sym("obscan_scan_model_clouds_release");
    api.image_release         = load_sym("obscan_image_release");
    api.frame_id              = load_sym("obscan_frame_get_frame_id");
    api.frame_cloud           = load_sym("obscan_frame_get_frame_cloud");
    api.frame_update          = load_sym("obscan_frame_get_update_model");
    api.frame_release         = load_sym("obscan_frame_release");
    api.frame_pose            = load_sym("obscan_frame_get_frame_pose");
    api.frame_track           = load_sym("obscan_frame_get_tracking_status");
    api.get_info              = load_sym("obscan_scan_get_infomation");
    api.get_default_opt       = load_sym("obscan_scan_get_default_opt_to_mesh_config");
    api.optimize              = load_sym("obscan_scan_optimization_to_mesh");
    api.get_opt_mesh          = load_sym("obscan_scan_get_optimization_mesh");
    api.get_pose              = load_sym("obscan_scan_get_global_pose");
    api.get_reg_pose          = load_sym("obscan_scan_get_registration_pose");
    api.cfg_depth             = load_sym("obscan_scan_config_depth_range");
    api.cfg_ir_exp            = load_sym("obscan_scan_config_ir_exposure_time");
    api.cfg_color_exp         = load_sym("obscan_scan_config_color_exposure_time");
    api.cfg_laser             = load_sym("obscan_scan_config_laser_current");
    api.cfg_light             = load_sym("obscan_scan_config_light_type");
    api.cfg_fill              = load_sym("obscan_scan_config_rgb_fill_light");
    api.cfg_super             = load_sym("obscan_scan_config_super_detail");
    api.get_mode              = load_sym("obscan_scan_get_mode_config");
    api.reconfig_mode         = load_sym("obscan_scan_reconfig_scan_mode_config");
    api.marker_opt            = load_sym("obscan_scan_marker_framework_optimization");
    api.frame_markers         = load_sym("obscan_frame_get_marker_datas");
    api.scan_markers          = load_sym("obscan_scan_get_markers");
    api.raw_cloud             = load_sym("obscan_scan_get_raw_cloud");
    api.set_markers_vis       = load_sym("obscan_scan_set_markers_visible");
    api.get_markers_vis       = load_sym("obscan_scan_get_markers_visible");
    api.img_display           = load_sym("obscan_image_get_display_image");
    api.create_edit           = load_sym("obscan_session_create_edit_mesh");
    api.find_holes            = load_sym("obscan_edit_mesh_find_mesh_holes");
    api.get_holes_num         = load_sym("obscan_edit_mesh_get_mesh_holes_num");
    api.fill_holes            = load_sym("obscan_edit_mesh_fill_mesh_holes");
    api.get_edited            = load_sym("obscan_edit_mesh_get_edited_mesh");
    api.confirm_edit          = load_sym("obscan_edit_mesh_confirm_or_cancel_result");
    api.destroy_edit          = load_sym("obscan_edit_mesh_destroy");
    api.mesh_default_cfg      = load_sym("obscan_session_get_default_meshlization_config");
    api.meshlize              = load_sym("obscan_session_meshlization");
    api.mesh_get              = load_sym("obscan_session_get_meshlization_mesh");
    api.img_advice            = load_sym("obscan_image_get_distance_advice");

    return api.context_create && api.create_scan && api.frame_release;
}

/* ------------------------------------------------------- frame queue */

#define QCAP 256
typedef struct { void *payload; int type; } QMsg;
static QMsg g_queue[QCAP];
static volatile LONG g_head, g_tail;
static volatile LONG g_stop;
static CRITICAL_SECTION g_lock;
static volatile LONG g_frames, g_images, g_clouds;
static volatile LONG g_rel_fail;
static volatile LONG g_track = -1;
static volatile DWORD g_track_ts;
static volatile DWORD g_growth_ts;
static volatile LONG g_markers = 0;
static volatile DWORD g_markers_ts;

/* ---------------------------------------------- held-frame experiment (RE)
 * Question: when the notification returns, is the frame dead, or only dead
 * because we released it? Hold one payload, never release it, and query it
 * from the main thread at increasing delays. A vectored handler catches the
 * faults so one bad call does not end the run.
 */
typedef struct { uint32_t num_points; void *points, *normals; float *radius; } Markers;

static jmp_buf g_fault_jmp;
static volatile LONG g_fault_armed;
static volatile LONG g_fault_hit;

static LONG CALLBACK fault_handler(EXCEPTION_POINTERS *ep) {
    (void)ep;
    if (!g_fault_armed) return EXCEPTION_CONTINUE_SEARCH;
    g_fault_armed = 0;
    InterlockedExchange(&g_fault_hit, 1);
    longjmp(g_fault_jmp, 1);
}

typedef OBScanStatus (*CallOutFn)(void *, void *);

/* 1 = returned (rc set), 0 = faulted, -1 = missing export */
static int guarded_call(CallOutFn fn, void *h, void *out, unsigned *rc) {
    if (!fn) return -1;
    g_fault_hit = 0;
    if (setjmp(g_fault_jmp) == 0) {
        g_fault_armed = 1;
        *rc = (unsigned)fn(h, out);
        g_fault_armed = 0;
        return 1;
    }
    return 0;
}

static int g_hold_test, g_hold_release, g_hold_cloud, g_hold_scan_markers;
static int g_hold_cycle;
static int g_hold_arm_fuse = -1;   /* arm the probe only when this fuse mode is applied */
static int g_applied_fuse = -1;
static void *g_hold_frame;
static DWORD g_hold_ts;
static int g_hold_step, g_hold_done;
static int g_cyc_idx;
static volatile DWORD g_cyc_cool;
static const DWORD g_hold_offsets[] = { 0, 250, 1000, 3000, 8000, 15000 };
#define HOLD_OFFS ((int)(sizeof g_hold_offsets / sizeof g_hold_offsets[0]))

/* one fresh held frame per delay: does it survive without being released? */
static void cycle_probe(void) {
    DWORD now = GetTickCount();
    if (!g_hold_frame) {
        if (g_cyc_idx >= HOLD_OFFS) {
            printf("  cycle done\n");
            fflush(stdout);
            g_hold_done = 1;
        }
        return;
    }
    if (now - g_hold_ts < g_hold_offsets[g_cyc_idx]) return;

    int i = g_cyc_idx;
    void *f = g_hold_frame;
    unsigned rc = 0;
    int r;

    Markers mk;
    memset(&mk, 0, sizeof mk);
    r = guarded_call((CallOutFn)api.frame_markers, f, &mk, &rc);
    printf("  cyc %d +%lums markers %s rc=0x%08x n=%u pts=%p nrm=%p rad=%p",
           i, (unsigned long)g_hold_offsets[i],
           r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc,
           (r == 1 && mk.num_points < 4096) ? mk.num_points : 0,
           (r == 1) ? mk.points : NULL, (r == 1) ? mk.normals : NULL,
           (r == 1) ? (void *)mk.radius : NULL);
    if (g_hold_cloud) {
        void *cloud = NULL;
        rc = 0;
        r = guarded_call((CallOutFn)api.frame_cloud, f, &cloud, &rc);
        printf(" | cloud %s rc=0x%08x p=%p",
               r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc, cloud);
    }
    printf(" | rel ");
    if (g_hold_release) {
        unsigned rrc = 0;
        r = guarded_call((CallOutFn)api.frame_release, f, NULL, &rrc);
        printf("%s rc=0x%08x", r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rrc);
    } else {
        printf("none");
    }
    printf("\n");
    fflush(stdout);

    g_hold_frame = NULL;
    g_cyc_idx++;
    g_cyc_cool = GetTickCount() + 400;
}

/* called from the main loop; queries the held frame on schedule */
static void hold_probe(void) {
    if (!g_hold_test) return;
    if (g_hold_cycle) { cycle_probe(); return; }
    if (!g_hold_frame) return;
    DWORD el = GetTickCount() - g_hold_ts;

    if (g_hold_step >= HOLD_OFFS) {
        if (g_hold_release) {
            unsigned rc = 0;
            int r = guarded_call((CallOutFn)api.frame_release, g_hold_frame, NULL, &rc);
            printf("  hold release %s rc=0x%08x\n",
                   r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc);
        } else {
            printf("  hold kept, never released\n");
        }
        fflush(stdout);
        g_hold_done = 1;
        g_hold_frame = NULL;
        return;
    }
    if (el < g_hold_offsets[g_hold_step]) return;
    g_hold_step++;

    unsigned rc = 0;
    int fid = -1;
    int r = guarded_call((CallOutFn)api.frame_id, g_hold_frame, &fid, &rc);
    printf("  hold +%ums id %s rc=0x%08x fid=%d", (unsigned)el,
           r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc, fid);

    void *pp = NULL; rc = 0;
    r = guarded_call((CallOutFn)api.frame_pose, g_hold_frame, &pp, &rc);
    printf(" | pose %s rc=0x%08x p=%p",
           r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc, pp);

    Markers mk; memset(&mk, 0, sizeof mk); rc = 0;
    r = guarded_call((CallOutFn)api.frame_markers, g_hold_frame, &mk, &rc);
    printf(" | markers %s rc=0x%08x n=%u pts=%p nrm=%p rad=%p",
           r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc,
           mk.num_points, mk.points, mk.normals, (void *)mk.radius);

    if (g_hold_cloud) {
        void *cloud = NULL; rc = 0;
        r = guarded_call((CallOutFn)api.frame_cloud, g_hold_frame, &cloud, &rc);
        printf(" | cloud %s rc=0x%08x p=%p",
               r == 1 ? "ok" : r == 0 ? "FAULT" : "nosym", rc, cloud);
    }
    printf("\n");
    fflush(stdout);
}
static int g_shm_ok;
static int g_started;
static int g_marker_test;
static int g_marker_poll = 1;
static int g_mode_acc = -1, g_mode_fov = -1, g_mode_fuse = -1, g_mode_type = -1;
static double g_mode_voxel = -1.0;
static int g_mode_super = -1;
static int g_mesh_closed = -1, g_mesh_fill = -1, g_mesh_smooth = -1, g_mesh_tris = 0;
static int g_mesh_out = 1;   /* 0 = raw optimization, 1 = processed */
static double g_opt_voxel = -1.0;
static float g_pose[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
static int g_pose_valid;
static int g_pose_src;   /* 0 none, 1 global, 2 per-frame (preferred) */

/* --------------------------------------- off-notification frame worker (RE)
 * Held-frame test result: frames are refcounted and stay valid after the
 * notification returns; the getters are one-shot per frame and only the
 * *notification thread* is unsafe. The callback parks the newest frame here,
 * the main loop does pose/markers/cloud and the release.
 */
static void *volatile g_mbox;
static int g_frame_cloud;
static volatile LONG g_want_frame;
static volatile LONG g_mbox_drop;
static volatile LONG g_raw_miss;
static int g_raw_scan = 0;        /* 1 = scan-level accumulated raw cloud */
static int g_cloud_only;          /* borrowed-frame test: cloud only, no pose */
static int g_frame_main;          /* do the query on the main thread */
static int g_frame_wait;          /* notifier waits for the worker */
static int g_inline_frame;        /* query the frame in the notifier itself */
static int g_model_off;           /* skip get_model_point_color_clouds */
static int g_lite;                /* skip main-loop scan polling (bisect) */
static int g_data_dump;           /* dump the data message descriptor */
static int g_raw_delay = 2500;    /* ms of scanning before frame clouds */
static int g_raw_every = 2;       /* query one frame in N (legacy) */
static int g_raw_query_ms = 150;  /* min ms between frame-cloud queries */
static DWORD g_scan_t0;
static int g_frame_debug;
static HANDLE g_frame_evt;
static HANDLE g_frame_done;
static HANDLE g_frame_thread;

/* raw feed (defined below, published from the worker) */
static HANDLE g_raw_map;
static unsigned char *g_raw_view;
static volatile LONG g_raw_ms;
static volatile LONG g_raw_n;
static int g_raw_gate = 200;     /* ms between raw frames (RAW_GATE) */
static void raw_publish(void *cp);

/* camera feed (viewfinder), same producer pattern */
#define IMG_NAME "scan_live_img1"
#define IMG_MAGIC 0x534C4931u
#define IMG_HDR 64
#define IMG_MAXW 1280
#define IMG_MAXH 1024
#define IMG_MAXB (IMG_MAXW * IMG_MAXH * 4)
static HANDLE g_img_map;
static unsigned char *g_img_view;
static volatile LONG g_img_w, g_img_h, g_img_fmt;
static volatile LONG g_dist_state = -1;   /* distance advice state */
static volatile LONG g_dist_value;        /* median distance, mm */
static volatile LONG g_dist_mm;
static volatile DWORD g_dist_ts;
static int g_depth_near = 150, g_depth_far = 300;
static int g_img_view_on = 1;
static void img_publish(const ImageData *d);

static void apply_pose_ptr(void *pp) {
    if (!pp) return;
    const double *d = (const double *)pp;
    if (isfinite(d[0]) && isfinite(d[12]) &&
        fabs(d[0]) <= 1.5 && fabs(d[5]) <= 1.5 && fabs(d[10]) <= 1.5 &&
        fabs(d[12]) < 5 && fabs(d[13]) < 5 && fabs(d[14]) < 5) {
        for (int i = 0; i < 16; i++) g_pose[i] = (float)d[i];
        g_pose_valid = 1;
        g_pose_src = 2;
    }
}

static void worker_frame(void *f) {
    unsigned rc = 0, urc = 0, crc = 0;
    int published = 0;
    int upd = 0;
    void *cloud = NULL;

    /* CrealityScan's per-frame order (from the Frida trace):
     * pose -> update -> cloud -> markers -> release, all off the notifier */
    if (!g_cloud_only && api.frame_pose) {
        void *pp = NULL;
        if (guarded_call((CallOutFn)api.frame_pose, f, &pp, &rc) == 1 && rc == 0)
            apply_pose_ptr(pp);
    }

    if (api.frame_update) {
        guarded_call((CallOutFn)api.frame_update, f, &upd, &urc);
    }

    /* raw frame cloud for the "what the scanner sees" view */
    if (g_raw_view && api.frame_cloud && g_scan_t0) {
        static DWORD last_q = 0;
        DWORD nowq = GetTickCount();
        if ((nowq - g_scan_t0) >= (DWORD)g_raw_delay &&
            (nowq - last_q) >= (DWORD)g_raw_query_ms) {
            last_q = nowq;
            LARGE_INTEGER f0, f1, freq;
            QueryPerformanceFrequency(&freq);
            QueryPerformanceCounter(&f0);
            OBScanStatus r = api.frame_cloud(f, &cloud);
            QueryPerformanceCounter(&f1);
            g_raw_ms = (LONG)((f1.QuadPart - f0.QuadPart) * 1000 / freq.QuadPart);
            crc = (unsigned)r;
            if (r == OB_OK && cloud) {
                published = 1;
                raw_publish(cloud);
            }
        }
    }

    if (g_frame_debug) {
        static DWORD last_dbg = 0;
        DWORD nowd = GetTickCount();
        if (nowd - last_dbg >= 1000) {
            last_dbg = nowd;
            uint32_t n = 0;
            void *pts = NULL;
            if (cloud) {
                memcpy(&n, cloud, 4);
                memcpy(&pts, (char *)cloud + 8, sizeof pts);
            }
            printf("  frame: pose rc=0x%08x update rc=0x%08x upd=%d cloud rc=0x%08x"
                   " cp=%p n=%u pts=%p\n", rc, urc, upd, crc, cloud, n, pts);
            fflush(stdout);
        }
    }

    /* marker positions: frame-level, one-shot, only meaningful in marker mode */
    if (!g_cloud_only && api.frame_markers && g_mode_fuse == 2) {
        static DWORD last_mk = 0;
        static LONG last_mn = -1;
        DWORD nowm = GetTickCount();
        if (nowm - last_mk >= 200) {
            last_mk = nowm;
            Markers mk;
            memset(&mk, 0, sizeof mk);
            int r = guarded_call((CallOutFn)api.frame_markers, f, &mk, &rc);
            if (r == 1 && rc == 0 && mk.num_points < 4096) {
                g_markers = (LONG)mk.num_points;
                g_markers_ts = nowm;
                if ((LONG)mk.num_points != last_mn) {
                    last_mn = (LONG)mk.num_points;
                    printf("  markers n=%u pts=%p\n", mk.num_points, mk.points);
                    fflush(stdout);
                }
            } else if (r == 0) {
                printf("  markers FAULT\n");
                fflush(stdout);
            }
        }
    }

    /* raw frame cloud debug print */
    if (g_frame_cloud && api.frame_cloud) {
        static DWORD last_fc = 0;
        DWORD nowf = GetTickCount();
        if (nowf - last_fc >= 1000) {
            last_fc = nowf;
            void *cp = NULL;
            int r = guarded_call((CallOutFn)api.frame_cloud, f, &cp, &rc);
            if (r == 1 && rc == 0 && cp) {
                uint32_t n = 0;
                void *pts = NULL;
                memcpy(&n, cp, 4);
                memcpy(&pts, (char *)cp + 8, sizeof pts);
                printf("  rawcloud n=%u pts=%p", n, pts);
                if (pts && n && n < 2000000) {
                    float p0[4] = { 0, 0, 0, 0 };
                    memcpy(p0, pts, sizeof p0);
                    printf(" p0=(%.3f %.3f %.3f i=%.2f)", p0[0], p0[1], p0[2], p0[3]);
                }
                printf("\n");
            } else {
                printf("  rawcloud %s rc=0x%08x p=%p\n",
                       r == 1 ? "null" : "FAULT", rc, cp);
            }
            fflush(stdout);
        }
    }

    api.frame_release(f);
    InterlockedExchange(&g_raw_miss, published ? 0 : 1);
}

/* waits for a borrowed frame and consumes it immediately: the SDK frame pool
 * is small, so the hold has to be sub-millisecond, not "next main-loop tick" */
static DWORD WINAPI frame_worker(LPVOID param) {
    (void)param;
    /* the SDK's colour/depth path uses Media Foundation: needs an MTA
     * apartment on the thread that queries the frame (the app's .NET thread
     * is MTA; a raw CreateThread is not, and msvproc faults) */
    CoInitializeEx(NULL, COINIT_MULTITHREADED);
    while (!g_stop) {
        if (WaitForSingleObject(g_frame_evt, 100) != WAIT_OBJECT_0) continue;
        void *f = (void *)InterlockedExchangePointer(
            (PVOID volatile *)&g_mbox, NULL);
        if (f) {
            worker_frame(f);
            SetEvent(g_frame_done);   /* let the notifier return */
        }
    }
    CoUninitialize();
    return 0;
}

static void consume_message(void *payload, int mtype) {
    if (!payload) return;
    const char *step = getenv("STEP");          /* id | cloud | release */
    int do_cloud = step && strstr(step, "cloud");   /* crashes inside the callback */
    int do_rel = !step || strstr(step, "release");

    int fid = -1;
    api.frame_id(payload, &fid);

    /* the descriptor type is authoritative: 0/1 are images, 2 is the frame */
    if (mtype >= 0 && mtype != 2) {
        /* image payload: grab the preview image, then hand it back */
        if (g_img_view_on && api.img_display && mtype == 0) {
            static DWORD last_img = 0;
            DWORD nowi = GetTickCount();
            if (nowi - last_img >= 66) {
                last_img = nowi;
                void *dp = NULL;
                if (api.img_display(payload, &dp) == OB_OK && dp) {
                    ImageData d;
                    memcpy(&d, dp, sizeof d);
                    img_publish(&d);
                }
            }
        }
        if (do_rel) api.image_release(payload);
        InterlockedIncrement(&g_images);
        return;
    }
    /* inline variant: same order as the app, but straight from the notifier */
    if (g_inline_frame && g_raw_view && !g_raw_scan) {
        worker_frame(payload);
        InterlockedIncrement(&g_frames);
        return;
    }
    /* borrow a frame for the raw feed only when the worker asks for one */
    if (g_raw_view && !g_raw_scan && !g_inline_frame &&
        InterlockedCompareExchange(&g_want_frame, 0, 1) == 1) {
        g_mbox = payload;              /* the frame worker queries + releases it */
        ResetEvent(g_frame_done);
        if (g_frame_evt) SetEvent(g_frame_evt);
        /* optional: hold the notifier here (the app's consumer runs during
         * its callback, but blocking the notifier stalls the pipeline) */
        if (!g_frame_wait) {
            InterlockedIncrement(&g_frames);
            return;
        }
        InterlockedIncrement(&g_frames);
        return;
    }
    /* held-frame experiment: stash one frame, deliberately do NOT release it */
    if (g_hold_test && !g_hold_frame && !g_hold_done &&
        (g_hold_arm_fuse < 0 || g_applied_fuse == g_hold_arm_fuse) &&
        (!g_hold_cycle || ((LONG)(GetTickCount() - g_cyc_cool) >= 0 &&
                           g_cyc_idx < HOLD_OFFS))) {
        g_hold_frame = payload;
        g_hold_ts = GetTickCount();
        g_hold_step = 0;
        InterlockedIncrement(&g_frames);
        printf("  hold: keeping frame id=%d%s, no release\n", fid,
               g_hold_cycle ? " (cycle)" : "");
        fflush(stdout);
        return;
    }
    if (do_cloud) {
        void *cloud = NULL;
        int upd = 0;
        if (api.frame_cloud(payload, &cloud) == OB_OK && cloud)
            InterlockedIncrement(&g_clouds);
        if (step && strstr(step, "update")) api.frame_update(payload, &upd);
    }
    /* per-frame camera pose: this is the live one (global_pose stays identity) */
    if (api.frame_pose) {        void *pp = NULL;
        if (api.frame_pose(payload, &pp) == OB_OK && pp) {
            static int dumps = 0;
            if (dumps < 3) {
                dumps++;
                uint64_t q[8];
                memcpy(q, pp, sizeof q);
                printf("  fpose raw %llx %llx %llx %llx %llx %llx %llx %llx\n",
                       (unsigned long long)q[0], (unsigned long long)q[1],
                       (unsigned long long)q[2], (unsigned long long)q[3],
                       (unsigned long long)q[4], (unsigned long long)q[5],
                       (unsigned long long)q[6], (unsigned long long)q[7]);
            }
            apply_pose_ptr(pp);
        }
    }
    /* per-frame tracking state: 0 ok, 1 lost, 2 ambiguous, 3 few points, ... */
    if (api.frame_track) {
        int ts = -1;
        if (api.frame_track(payload, &ts) == OB_OK && ts >= 0 && ts < 16) {
            static LONG last_tr = -2;
            g_track = ts;
            g_track_ts = GetTickCount();
            if (ts != last_tr) { last_tr = ts; printf("  track=%d\n", ts); }
        }
    }
    /* marker queries live in worker_frame (off the notification thread);
     * calling frame_get_marker_datas here crashes the SDK detector */
    if (do_rel) api.frame_release(payload);
    InterlockedIncrement(&g_frames);
}

static int on_device_msg(void *a0, void *a1, void *a2, void *a3) {
    (void)a0; (void)a1; (void)a2; (void)a3;
    return 1;
}

static int on_data_msg(void *a0, void *a1, void *a2, void *a3) {
    (void)a1; (void)a2; (void)a3;
    /* descriptor: type byte at +0x0, payload at +0x8 */
    int mtype = a0 ? (int)(*(const unsigned char *)a0) : -1;
    void *payload = a0 ? *(void **)((char *)a0 + 8) : NULL;
    if (!payload) return 1;

    if (g_data_dump) {
        static int n = 0;
        if (n < 16) {
            n++;
            unsigned char *b = (unsigned char *)a0;
            printf("  msg%d:", n);
            for (int i = 0; i < 32; i++) printf(" %02x", b[i]);
            int fid0 = -1;
            OBScanStatus frc = api.frame_id(payload, &fid0);
            printf("  frame_id rc=0x%08x id=%d\n", (unsigned)frc, fid0);
            fflush(stdout);
        }
    }

    if (g_drain_inline) {
        consume_message(payload, mtype);
    } else if (g_drain_queue) {
        LONG h = g_head;
        if (h - g_tail < QCAP) {
            g_queue[h % QCAP].payload = payload;
            g_queue[h % QCAP].type = mtype;
            InterlockedIncrement(&g_head);
        }
    }
    /* return 0 when we take ownership (queue mode), 1 like the app otherwise */
    return g_drain_queue ? 0 : 1;
}

static int on_proc_msg(void *a0, void *a1, void *a2, void *a3) {
    (void)a0; (void)a1; (void)a2; (void)a3;
    return 0;
}

static DWORD WINAPI consumer_thread(LPVOID param) {
    (void)param;
    while (!g_stop) {
        LONG t = g_tail;
        if (t == g_head) { Sleep(1); continue; }
        QMsg m = g_queue[t % QCAP];
        InterlockedIncrement(&g_tail);
        consume_message(m.payload, m.type);
    }
    return 0;
}

/* ------------------------------------------------------ accumulation */

typedef struct { int32_t x, y, z; } Voxel;

#define ACC_CAP (1u << 22)
static int64_t *acc_keys;     /* -1 = empty */
static uint32_t *acc_idx;     /* index+1 into points */
static float *acc_pts;        /* 3 floats per point */
static uint8_t *acc_col;      /* 3 bytes per point */
static uint8_t *acc_hits;     /* confidence: times this voxel was seen */
static uint32_t acc_n, acc_cap;

static uint64_t hash64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33; return x;
}

static int acc_init(void) {
    acc_keys = malloc(sizeof(int64_t) * ACC_CAP);
    acc_idx = calloc(ACC_CAP, sizeof(uint32_t));
    if (!acc_keys || !acc_idx) return 0;
    memset(acc_keys, 0xFF, sizeof(int64_t) * ACC_CAP);
    acc_cap = 1u << 20;
    acc_pts = malloc(sizeof(float) * 3 * acc_cap);
    acc_col = malloc(3 * acc_cap);
    acc_hits = calloc(acc_cap, 1);
    if (!acc_pts || !acc_col || !acc_hits) return 0;
    acc_n = 0;
    return 1;
}

static void acc_add(const float *pts, const uint8_t *cols, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        const float *p = pts + i * 4;
        const uint8_t *c = cols + i * 4;
        if (!(p[0] == p[0]) || !(p[1] == p[1]) || !(p[2] == p[2])) continue;

        Voxel v = { (int32_t)lroundf(p[0] * 1000.0f),
                    (int32_t)lroundf(p[1] * 1000.0f),
                    (int32_t)lroundf(p[2] * 1000.0f) };
        int64_t key = ((int64_t)v.x << 42) ^ ((int64_t)v.y << 21) ^ v.z;
        key = (int64_t)hash64((uint64_t)key);

        uint32_t slot = (uint32_t)(key & (ACC_CAP - 1));
        for (uint32_t probe = 0; probe < 16; probe++) {
            if (acc_keys[slot] == key) {
                uint32_t pi = acc_idx[slot] - 1;
                if (acc_hits[pi] < 255) acc_hits[pi]++;
                goto next;
            }
            if (acc_keys[slot] == -1) {
                if (acc_n >= acc_cap) {
                    acc_cap *= 2;
                    acc_pts = realloc(acc_pts, sizeof(float) * 3 * acc_cap);
                    acc_col = realloc(acc_col, 3 * acc_cap);
                    acc_hits = realloc(acc_hits, acc_cap);
                }
                acc_keys[slot] = key;
                acc_idx[slot] = acc_n + 1;
                memcpy(acc_pts + acc_n * 3, p, sizeof(float) * 3);
                memcpy(acc_col + acc_n * 3, c, 3);
                acc_hits[acc_n] = 1;
                acc_n++;
                goto next;
            }
            slot = (slot + 1) & (ACC_CAP - 1);
        }
    next:;
    }
}

static int write_ply(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fprintf(f, "ply\nformat binary_little_endian 1.0\n"
               "element vertex %u\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\n"
               "end_header\n", acc_n);
    for (uint32_t i = 0; i < acc_n; i++) {
        fwrite(acc_pts + i * 3, sizeof(float), 3, f);
        fwrite(acc_col + i * 3, 1, 3, f);
    }
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------ shm publish */

#define SHM_NAME   "scan_live_v1"
#define SHM_MAGIC  0x534C5631u
#define SHM_HDR    512
#define SHM_MAXP   400000
#define SHM_SLOTS  3

static HANDLE g_map;
static unsigned char *g_view;

static int shm_open(void) {
    DWORD size = SHM_HDR + SHM_SLOTS * SHM_MAXP * 16;
    g_map = OpenFileMappingA(FILE_MAP_WRITE, FALSE, SHM_NAME);
    if (!g_map)
        g_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                   0, size, SHM_NAME);
    if (!g_map) return 0;
    g_view = (unsigned char *)MapViewOfFile(g_map, FILE_MAP_WRITE, 0, 0, 0);
    if (!g_view) return 0;

    uint32_t magic = 0;
    memcpy(&magic, g_view, 4);
    if (magic != SHM_MAGIC) {
        memset(g_view, 0, size);
        uint32_t m = SHM_MAGIC, mp = SHM_MAXP;
        uint16_t ver = 1, hs = SHM_HDR, sc = SHM_SLOTS, ps = 16;
        memcpy(g_view + 0, &m, 4);
        memcpy(g_view + 4, &ver, 2);
        memcpy(g_view + 6, &hs, 2);
        memcpy(g_view + 8, &sc, 2);
        memcpy(g_view + 10, &ps, 2);
        memcpy(g_view + 12, &mp, 4);
    }
    return 1;
}

static void shm_publish(void) {
    if (g_view) {
        /* header flags: low byte = distance zone 0..4 (0 too close, 4 too far),
         * bits 8..23 = median distance in mm, 5 = no reading */
        LONG mm = g_dist_mm;
        uint32_t zone = 5;
        if (mm > 0 && (GetTickCount() - g_dist_ts) < 2000) {
            float t = ((float)mm - (float)g_depth_near) /
                      (float)(g_depth_far - g_depth_near);
            int s = (int)(t * 4.0f + 0.5f);
            if (s < 0) s = 0;
            if (s > 4) s = 4;
            zone = (uint32_t)s;
        }
        uint32_t val = (mm > 0 && mm < 65535) ? (uint32_t)mm : 0;
        uint32_t packed = (zone & 0xFFu) | ((val & 0xFFFFu) << 8);
        memcpy(g_view + 16, &packed, 4);
    }
    if (!g_view || acc_n == 0) return;
    uint32_t maxp = 0;
    memcpy(&maxp, g_view + 12, 4);
    if (!maxp) return;
    uint32_t n = acc_n > maxp ? maxp : acc_n;

    uint64_t seq = 0;
    memcpy(&seq, g_view + 24, 8);
    seq++;
    uint32_t idx = (uint32_t)(seq % SHM_SLOTS);
    unsigned char *data = g_view + SHM_HDR + (size_t)idx * maxp * 16;

    float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
    for (uint32_t i = 0; i < n; i++) {
        const float *p = acc_pts + i * 3;
        const uint8_t *c = acc_col + i * 3;
        unsigned char *d = data + (size_t)i * 16;
        memcpy(d, p, 12);
        d[12] = c[0]; d[13] = c[1]; d[14] = c[2];
        d[15] = acc_hits ? acc_hits[i] : 255;
        for (int k = 0; k < 3; k++) {
            if (p[k] < mn[k]) mn[k] = p[k];
            if (p[k] > mx[k]) mx[k] = p[k];
        }
    }

    uint64_t ts = (uint64_t)GetTickCount64() * 1000000ull;
    unsigned char *meta = g_view + 64 + (size_t)idx * 128;
    memcpy(meta + 0, &seq, 8);
    memcpy(meta + 8, &ts, 8);
    memcpy(meta + 16, &n, 4);
    /* flags: low byte = tracking state + 1, 0 = no fresh state */
    LONG tr = g_track;
    uint32_t tflags = 0;
    DWORD nowt = GetTickCount();
    if (tr >= 0 && (nowt - g_track_ts) < 500) {
        tflags = (uint32_t)(tr + 1);
    } else if (g_started) {
        /* fallback: the model growing means frames are being fused */
        int ok = (nowt - g_growth_ts) < 1500;
        tflags = (uint32_t)((ok ? 0 : 1) + 1);
    }
    memcpy(meta + 20, &tflags, 4);
    /* bits 8..15: visible marker count */
    if (g_markers > 0 && (GetTickCount() - g_markers_ts) < 500) {
        uint32_t mk = (uint32_t)g_markers;
        if (mk > 255) mk = 255;
        tflags |= mk << 8;
        memcpy(meta + 20, &tflags, 4);
    }
    memcpy(meta + 24, mn, 12);
    memcpy(meta + 36, mx, 12);
    memcpy(meta + 48, g_pose, 64);

    memcpy(g_view + 32, &ts, 8);       /* write_ns first */
    memcpy(g_view + 24, &seq, 8);      /* then publish */
}

/* --------------------------------------------------------- raw feed shm */
/* Same slot layout as scan_live_v1, so the Blender reader is reused.
 * Contents: the per-frame depth cloud (camera space) + that frame's pose. */
#define RAW_NAME   "scan_live_raw1"
#define RAW_MAGIC  0x534C5631u
#define RAW_HDR    512
#define RAW_MAXP   400000
#define RAW_SLOTS  3

static int raw_open(void) {
    DWORD size = RAW_HDR + RAW_SLOTS * RAW_MAXP * 16;
    g_raw_map = OpenFileMappingA(FILE_MAP_WRITE, FALSE, RAW_NAME);
    if (!g_raw_map)
        g_raw_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                       0, size, RAW_NAME);
    if (!g_raw_map) return 0;
    g_raw_view = (unsigned char *)MapViewOfFile(g_raw_map, FILE_MAP_WRITE, 0, 0, 0);
    if (!g_raw_view) return 0;

    uint32_t magic = 0;
    memcpy(&magic, g_raw_view, 4);
    if (magic != RAW_MAGIC) {
        memset(g_raw_view, 0, size);
        uint32_t m = RAW_MAGIC, mp = RAW_MAXP;
        uint16_t ver = 1, hs = RAW_HDR, sc = RAW_SLOTS, ps = 16;
        memcpy(g_raw_view + 0, &m, 4);
        memcpy(g_raw_view + 4, &ver, 2);
        memcpy(g_raw_view + 6, &hs, 2);
        memcpy(g_raw_view + 8, &sc, 2);
        memcpy(g_raw_view + 10, &ps, 2);
        memcpy(g_raw_view + 12, &mp, 4);
    }
    return 1;
}

/* cp points at OBScanPointClouds { u32 num_points; OBScanPoint*; normals* }
 * OBScanPoint = { f32 x, y, z, intensity } in camera space (metres). */
static void raw_publish(void *cp) {
    if (!g_raw_view || !cp) return;
    uint32_t n = 0;
    void *pts = NULL;
    memcpy(&n, cp, 4);
    memcpy(&pts, (char *)cp + 8, sizeof pts);
    if (n == 0 || !pts || n > 2000000) return;

    uint32_t maxp = 0;
    memcpy(&maxp, g_raw_view + 12, 4);
    if (!maxp) return;
    if (n > 400000) return;            /* full frame clouds are ~150k */
    if (n > maxp) n = maxp;
    /* the cloud struct comes back half-initialised sometimes: make sure the
     * point range is actually committed before touching it */
    {
        MEMORY_BASIC_INFORMATION mbi;
        size_t span = (size_t)n * 16;
        if (VirtualQuery(pts, &mbi, sizeof mbi) != sizeof mbi) return;
        if (mbi.State != MEM_COMMIT) return;
        if ((char *)pts + span > (char *)mbi.BaseAddress + mbi.RegionSize) {
            if (VirtualQuery((char *)pts + span - 1, &mbi, sizeof mbi) != sizeof mbi)
                return;
            if (mbi.State != MEM_COMMIT) return;
        }
    }
    g_raw_n = (LONG)n;

    uint64_t seq = 0;
    memcpy(&seq, g_raw_view + 24, 8);
    seq++;
    uint32_t idx = (uint32_t)(seq % RAW_SLOTS);
    unsigned char *data = g_raw_view + RAW_HDR + (size_t)idx * maxp * 16;

    float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
    uint32_t hist[1001];
    uint32_t hcount = 0;
    memset(hist, 0, sizeof hist);
    const float *src = (const float *)pts;
    for (uint32_t i = 0; i < n; i++) {
        const float *p = src + (size_t)i * 4;
        unsigned char *d = data + (size_t)i * 16;
        if (!(p[0] == p[0]) || !(p[1] == p[1]) || !(p[2] == p[2])) {
            d[0] = d[1] = d[2] = 0;
            d[12] = d[13] = d[14] = 0; d[15] = 0;
            continue;
        }
        memcpy(d, p, 12);
        /* grey-blue so the raw feed reads differently from the fused cloud */
        d[12] = 180; d[13] = 195; d[14] = 220; d[15] = 255;
        for (int k = 0; k < 3; k++) {
            if (p[k] < mn[k]) mn[k] = p[k];
            if (p[k] > mx[k]) mx[k] = p[k];
        }
        float zz = p[2];
        if (zz > 0.0f && zz < 1.0f) {
            int b = (int)(zz * 1000.0f);
            if (b >= 0 && b <= 1000) { hist[b]++; hcount++; }
        }
    }

    /* median z = how far the surface in view is, for the distance bar */
    if (hcount > 100) {
        uint32_t acc = 0;
        for (int i = 0; i <= 1000; i++) {
            acc += hist[i];
            if (acc * 2 >= hcount) {
                if (i > 0) { g_dist_mm = i; g_dist_ts = GetTickCount(); }
                break;
            }
        }
    }

    uint64_t ts = (uint64_t)GetTickCount64() * 1000000ull;
    unsigned char *meta = g_raw_view + 64 + (size_t)idx * 128;
    memcpy(meta + 0, &seq, 8);
    memcpy(meta + 8, &ts, 8);
    memcpy(meta + 16, &n, 4);
    uint32_t flags = 0;
    memcpy(meta + 20, &flags, 4);
    memcpy(meta + 24, mn, 12);
    memcpy(meta + 36, mx, 12);
    if (g_raw_scan) {
        /* scan_get_raw_cloud is already in world space: no pose transform */
        static const float ident[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
        memcpy(meta + 48, ident, 64);
    } else {
        memcpy(meta + 48, g_pose, 64);  /* camera-to-world for this frame */
    }

    memcpy(g_raw_view + 32, &ts, 8);
    memcpy(g_raw_view + 24, &seq, 8);  /* publish last */
}

/* ------------------------------------------------------- image publish */

static int img_open(void) {
    DWORD size = IMG_HDR + 2 * IMG_MAXB;
    g_img_map = OpenFileMappingA(FILE_MAP_WRITE, FALSE, IMG_NAME);
    if (!g_img_map)
        g_img_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                       0, size, IMG_NAME);
    if (!g_img_map) return 0;
    g_img_view = (unsigned char *)MapViewOfFile(g_img_map, FILE_MAP_WRITE, 0, 0, 0);
    if (!g_img_view) return 0;

    uint32_t magic = 0;
    memcpy(&magic, g_img_view, 4);
    if (magic != IMG_MAGIC) {
        memset(g_img_view, 0, size);
        uint32_t m = IMG_MAGIC;
        uint16_t ver = 1, hs = IMG_HDR;
        memcpy(g_img_view + 0, &m, 4);
        memcpy(g_img_view + 4, &ver, 2);
        memcpy(g_img_view + 6, &hs, 2);
    }
    return 1;
}

static void img_publish(const ImageData *d) {
    if (!g_img_view || !d || !d->data) return;
    int w = d->w, h = d->h, stride = d->stride;
    if (w <= 0 || h <= 0 || w > IMG_MAXW || h > IMG_MAXH) return;
    int bpp = (d->format == 4) ? 4 : (d->format == 1) ? 3 :
              (d->format == 0) ? 1 : (d->format == 2) ? 2 : 0;
    if (!bpp) return;
    /* the SDK's stride field is bytes per pixel, not bytes per row */
    if (stride < w * bpp) stride = w * bpp;

    static int logged = 0;
    if (logged < 3) {
        logged++;
        printf("  image %dx%d stride=%d format=%d\n", w, h, stride, d->format);
        fflush(stdout);
    }

    uint32_t seq = 0;
    memcpy(&seq, g_img_view + 16, 4);
    seq++;
    uint32_t idx = seq & 1;
    unsigned char *dst = g_img_view + IMG_HDR + (size_t)idx * IMG_MAXB;
    const unsigned char *src = (const unsigned char *)d->data;

    for (int y = 0; y < h; y++) {
        const unsigned char *s = src + (size_t)y * stride;
        unsigned char *o = dst + (size_t)y * w * 4;
        switch (d->format) {
        case 4:  /* RGBA8888 */
            memcpy(o, s, (size_t)w * 4);
            break;
        case 1:  /* RGB888 */
            for (int x = 0; x < w; x++) {
                o[x * 4 + 0] = s[x * 3 + 0];
                o[x * 4 + 1] = s[x * 3 + 1];
                o[x * 4 + 2] = s[x * 3 + 2];
                o[x * 4 + 3] = 255;
            }
            break;
        case 0:  /* Y8 */
            for (int x = 0; x < w; x++) {
                unsigned char v = s[x];
                o[x * 4 + 0] = o[x * 4 + 1] = o[x * 4 + 2] = v;
                o[x * 4 + 3] = 255;
            }
            break;
        case 2:  /* DEPTH16: grey from the high byte */
            for (int x = 0; x < w; x++) {
                unsigned char v = s[x * 2 + 1];
                o[x * 4 + 0] = o[x * 4 + 1] = o[x * 4 + 2] = v;
                o[x * 4 + 3] = 255;
            }
            break;
        default:
            return;
        }
    }

    uint16_t uw = (uint16_t)w, uh = (uint16_t)h, ust = (uint16_t)stride;
    uint16_t ufmt = (uint16_t)d->format;
    uint32_t bytes = (uint32_t)w * (uint32_t)h * 4u;
    uint64_t ts = GetTickCount64() * 1000000ull;
    memcpy(g_img_view + 8, &uw, 2);
    memcpy(g_img_view + 10, &uh, 2);
    memcpy(g_img_view + 12, &ust, 2);
    memcpy(g_img_view + 14, &ufmt, 2);
    memcpy(g_img_view + 20, &bytes, 4);
    memcpy(g_img_view + 24, &ts, 8);
    memcpy(g_img_view + 16, &seq, 4);   /* publish last */

    g_img_w = w; g_img_h = h; g_img_fmt = d->format;
}

/* ------------------------------------------------------- mesh publish */

#define MESH_NAME  "scan_live_mesh3"
#define MESH_MAGIC 0x4D455348u
#define MESH_HDR   64
#define MESH_VCAP  2000000u
#define MESH_ICAP  12000000u

static HANDLE g_mesh_map;
static unsigned char *g_mesh_view;

static int mesh_open(void) {
    DWORD size = MESH_HDR + MESH_VCAP * 16 + MESH_ICAP * 4;
    g_mesh_map = OpenFileMappingA(FILE_MAP_WRITE, FALSE, MESH_NAME);
    if (!g_mesh_map)
        g_mesh_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                        0, size, MESH_NAME);
    if (!g_mesh_map) return 0;
    g_mesh_view = (unsigned char *)MapViewOfFile(g_mesh_map, FILE_MAP_WRITE, 0, 0, 0);
    if (!g_mesh_view) return 0;
    uint32_t magic = 0;
    memcpy(&magic, g_mesh_view, 4);
    if (magic != MESH_MAGIC) {
        memset(g_mesh_view, 0, size);
        uint32_t m = MESH_MAGIC, vc = MESH_VCAP, ic = MESH_ICAP;
        uint16_t ver = 1, hs = MESH_HDR;
        memcpy(g_mesh_view + 0, &m, 4);
        memcpy(g_mesh_view + 4, &ver, 2);
        memcpy(g_mesh_view + 6, &hs, 2);
        memcpy(g_mesh_view + 24, &vc, 4);
        memcpy(g_mesh_view + 28, &ic, 4);
    }
    return 1;
}

static void mesh_publish(const void *verts, uint32_t vcount,
                         const void *idx, uint32_t icount) {
    if (!g_mesh_view || !vcount) return;
    uint32_t vcap = 0, icap = 0;
    memcpy(&vcap, g_mesh_view + 24, 4);
    memcpy(&icap, g_mesh_view + 28, 4);
    if (!vcap || !icap) return;
    if (vcount > vcap) vcount = vcap;
    if (icount > icap) icount = icap;

    memcpy(g_mesh_view + MESH_HDR, verts, (size_t)vcount * 16);
    memcpy(g_mesh_view + MESH_HDR + (size_t)vcap * 16, idx, (size_t)icount * 4);

    uint64_t seq = 0;
    memcpy(&seq, g_mesh_view + 16, 8);
    seq++;
    memcpy(g_mesh_view + 8, &vcount, 4);
    memcpy(g_mesh_view + 12, &icount, 4);
    memcpy(g_mesh_view + 16, &seq, 8);   /* publish last */
}

/* -------------------------------------------------------------- main */

static volatile float g_progress = -1.0f;

static void progress_cb(float p) { g_progress = p; }
static void status_cb(int s) { printf("  status 0x%08x\n", (unsigned)s); }

static void write_state(const char *fmt, ...) {
    char buf[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE *f = fopen("host_state.txt", "wb");
    if (!f) return;
    fputs(buf, f);
    fclose(f);
}

static volatile LONG g_opt_status = -2;
static void opt_status_cb(int s) { g_opt_status = s; }

static void on_sigint(int sig) { (void)sig; g_stop = 1; }

/* ---- scan lifecycle (also used by the command file) ---- */

static void *g_sess, *g_scan;

static void acc_clear(void) {
    memset(acc_keys, 0xFF, sizeof(int64_t) * ACC_CAP);
    memset(acc_idx, 0, sizeof(uint32_t) * ACC_CAP);
    if (acc_hits) memset(acc_hits, 0, acc_cap);
    acc_n = 0;
}

static int start_scan(void *scan) {
    if (api.preview(scan, (void *)progress_cb, (void *)status_cb) != OB_OK)
        return 0;
    Sleep(1800);
    for (int i = 0; i < 6; i++) {
        if (api.start(scan) == OB_OK) {
        g_started = 1;
        g_scan_t0 = GetTickCount();
        if (g_mode_fuse == 2 && api.marker_opt) {
            OBScanStatus mrc = api.marker_opt(scan, (void *)progress_cb,
                                              (void *)status_cb);
            printf("  marker_framework_optimization rc=0x%08x\n", (unsigned)mrc);
        }
        return 1;
    }
        Sleep(700);
    }
    return 0;
}

static int new_scan(void) {
    if (g_scan) {
        api.pause(g_scan, 0);
        api.stop(g_scan, (void *)progress_cb, (void *)status_cb, 1);
    }
    g_started = 0;
    acc_clear();
    write_state("resetting 0");
    if (g_hold_test) {   /* restart the held-frame experiment on a fresh scan */
        g_hold_frame = NULL;
        g_cyc_idx = 0;
        g_hold_step = 0;
        g_hold_done = 0;
        printf("  hold: cycle restarted\n");
    }

    ModeConfig mc;
    api.mode_init(&mc);
    mc.scan_mode = 2; mc.accuracy = 1; mc.fuse_mode = 1;
    mc.frame_rate = 0; mc.voxel_size = 0.0; mc.detail_voxel_size = 0.0;
    if (g_mode_acc >= 0) mc.accuracy = g_mode_acc;
    if (g_mode_fov >= 0) mc.scan_fov = g_mode_fov;
    if (g_mode_fuse >= 0) mc.fuse_mode = g_mode_fuse;
    if (g_mode_type >= 0) mc.scan_type = g_mode_type;
    if (g_mode_voxel >= 0) {
        mc.voxel_size = g_mode_voxel;
        mc.detail_voxel_size = g_mode_voxel;
    }
    ScanConfig cfg = { mc, "standalone" };
    void *s = NULL;
    printf("  create_scan mode scan_mode=%d acc=%d fov=%d fuse=%d type=%d voxel=%.3f\n",
           mc.scan_mode, mc.accuracy, mc.scan_fov, mc.fuse_mode, mc.scan_type,
           mc.voxel_size);
    OBScanStatus rc = api.create_scan(g_sess, &cfg, &s);
    printf("  create_scan rc=0x%08x ptr=%p\n", (unsigned)rc, s);
    if (rc != OB_OK && mc.voxel_size != 0.0) {
        printf("  retry with voxel=0 (auto)\n");
        mc.voxel_size = 0.0;
        mc.detail_voxel_size = 0.0;
        cfg.mode = mc;
        s = NULL;
        rc = api.create_scan(g_sess, &cfg, &s);
        printf("  create_scan retry rc=0x%08x ptr=%p\n", (unsigned)rc, s);
    }
    if (rc != OB_OK || !s) {
        printf("  create_scan failed rc=0x%08x\n", (unsigned)rc);
        write_state("reset failed 0x%08x", (unsigned)rc);
        return 0;
    }
    g_scan = s;
    api.config_depth_range(s, 150, 300);
    if (api.get_mode) {
        ModeConfig chk;
        memset(&chk, 0, sizeof chk);
        if (api.get_mode(s, &chk) == OB_OK)
            printf("  applied mode acc=%d fov=%d fuse=%d type=%d voxel=%.3f\n",
                   chk.accuracy, chk.scan_fov, chk.fuse_mode, chk.scan_type,
                   chk.voxel_size);
        g_applied_fuse = chk.fuse_mode;
    }
    if (api.set_markers_vis && api.get_mode) {
        ModeConfig chk2;
        memset(&chk2, 0, sizeof chk2);
        if (api.get_mode(s, &chk2) == OB_OK && chk2.fuse_mode == 2) {
            int vis = 1;
            printf("  markers_visible set rc=0x%08x\n",
                   (unsigned)api.set_markers_vis(s, 1));
            if (api.get_markers_vis && api.get_markers_vis(s, &vis) == OB_OK)
                printf("  markers_visible readback %d\n", vis);
        }
    }
    return start_scan(s);
}

/* finish the scan, fuse, and publish the mesh for the relay/Blender */
static int process_mesh(void);

static int finish_scan(void) {
    if (!g_scan) return 0;
    api.pause(g_scan, 0);
    api.stop(g_scan, (void *)progress_cb, (void *)status_cb, 1);
    g_started = 0;

    /* super detail is an optimization-step flag: set it once the scan is
     * stopped (it returns MULTI_CALLED while running or at creation) */
    if (g_mode_super >= 0 && api.cfg_super) {
        OBScanStatus src = api.cfg_super(g_scan, g_mode_super);
        printf("  super_detail %d rc=0x%08x\n", g_mode_super, (unsigned)src);
    }

    OptConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    if (!api.get_default_opt || api.get_default_opt(g_scan, &cfg) != OB_OK) {
        cfg.compute_speed = 1;
        cfg.voxel_size = 0.4012f;
        cfg.credible_ratio = 0.7f;
        cfg.export_format = 2;
    }
    if (g_opt_voxel > 0.0) cfg.voxel_size = (float)g_opt_voxel;
    printf("  fuse config voxel=%.4f credible=%.3f speed=%d\n",
           cfg.voxel_size, cfg.credible_ratio, cfg.compute_speed);

    g_opt_status = -2;
    g_progress = 0.0f;
    OBScanStatus rc = api.optimize(g_scan, (void *)progress_cb, &cfg,
                                   (void *)opt_status_cb);
    printf("  fuse rc=0x%08x (voxel=%.4f)\n", (unsigned)rc, cfg.voxel_size);
    if (rc != OB_OK) return 0;

    for (int i = 0; i < 1200 && g_opt_status == -2; i++) {
        Sleep(250);
        if ((i & 3) == 0) {
            int pct = (int)(g_progress * 100.0f);
            if (pct < 0) pct = 0;
            if (pct > 99) pct = 99;
            printf("  fuse %d%%\n", pct);
            write_state("fusing %d%%", pct);
            if (g_shm_ok) shm_publish();
        }
    }
    printf("  fuse status=%ld\n", (long)g_opt_status);

    TriangleMesh m;
    memset(&m, 0, sizeof m);
    if (api.get_opt_mesh(g_scan, &m) != OB_OK || !m.num_vertices) {
        printf("  get_optimization_mesh failed\n");
        return 0;
    }
    if (g_mesh_out == 0) {
        /* raw optimization mesh only */
        mesh_publish(m.vertices, m.num_vertices, m.triangles, m.num_triangles * 3);
        write_state("mesh %u %u", m.num_vertices, m.num_triangles);
        printf("  mesh (raw) v=%u tris=%u -> %s\n", m.num_vertices,
               m.num_triangles, MESH_NAME);
        return 1;
    }
    /* the app then meshlizes at session level: closes holes, smooths,
     * simplifies. create_edit_mesh (manual hole filling) only works after
     * this exists. */
    if (process_mesh()) {
        printf("  processed mesh published\n");
    } else {
        mesh_publish(m.vertices, m.num_vertices, m.triangles, m.num_triangles * 3);
        write_state("mesh %u %u", m.num_vertices, m.num_triangles);
        printf("  mesh (raw fallback) v=%u tris=%u -> %s\n", m.num_vertices,
               m.num_triangles, MESH_NAME);
    }
    return 1;
}

/* ------------------------------------------------------------ hole filling */

static volatile LONG g_edit_status = -2;
static void edit_status_cb(int s) { g_edit_status = s; }

static int wait_edit(int seconds) {
    for (int i = 0; i < seconds * 10; i++) {
        if (g_edit_status != -2) return 1;
        Sleep(100);
    }
    return 0;
}

static int fill_holes(void) {
    if (!g_scan || !g_sess || !api.create_edit || !api.find_holes ||
        !api.fill_holes || !api.get_edited) {
        printf("  fill holes: edit-mesh api unavailable\n");
        return 0;
    }
    void *edit = NULL;
    g_edit_status = -2;
    OBScanStatus rc = api.create_edit(g_sess, &edit, EDIT_OBJ_MESHLIZATION,
                                      (void *)progress_cb, (void *)edit_status_cb);
    printf("  edit create rc=0x%08x edit=%p\n", (unsigned)rc, edit);
    if (rc != OB_OK || !edit) return 0;
    if (!wait_edit(30)) { printf("  edit create timeout\n"); api.destroy_edit(&edit); return 0; }
    printf("  edit create status=%ld\n", (long)g_edit_status);

    g_edit_status = -2;
    rc = api.find_holes(edit, (void *)progress_cb, (void *)edit_status_cb);
    printf("  find holes rc=0x%08x\n", (unsigned)rc);
    if (rc != OB_OK) { api.destroy_edit(&edit); return 0; }
    if (!wait_edit(60)) { printf("  find holes timeout\n"); api.destroy_edit(&edit); return 0; }

    int nh = -1;
    if (api.get_holes_num) {
        for (int i = 0; i < 100; i++) {          /* find is async: poll */
            int n = 0;
            OBScanStatus hrc = api.get_holes_num(edit, &n);
            if (hrc == OB_OK) { nh = n; break; }
            Sleep(100);
        }
    }
    printf("  holes found: %d\n", nh);

    if (nh > 0) {
        uint32_t *ids = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)nh);
        if (!ids) { api.destroy_edit(&edit); return 0; }
        for (int i = 0; i < nh; i++) ids[i] = (uint32_t)i;
        FillHoleParams p;
        memset(&p, 0, sizeof p);
        p.method = FILL_METHOD_TANGENT;
        p.holes.idx = ids;
        p.holes.idx_num = nh;
        g_edit_status = -2;
        rc = api.fill_holes(edit, (void *)progress_cb, &p, (void *)edit_status_cb);
        printf("  fill %d holes rc=0x%08x\n", nh, (unsigned)rc);
        int ok = (rc == OB_OK) && wait_edit(180);
        free(ids);
        if (!ok) {
            printf("  fill holes failed/timed out (status=%ld)\n",
                   (long)g_edit_status);
            api.destroy_edit(&edit);
            return 0;
        }
        printf("  fill status=%ld\n", (long)g_edit_status);
    }

    TriangleMesh m, hm;
    memset(&m, 0, sizeof m);
    memset(&hm, 0, sizeof hm);
    for (int i = 0; i < 100; i++) {              /* result is async too */
        rc = api.get_edited(edit, MESH_EDIT_FILL_HOLE, &m, &hm);
        if (rc == OB_OK && m.num_vertices) break;
        Sleep(100);
    }
    printf("  edited mesh rc=0x%08x v=%u tris=%u\n", (unsigned)rc,
           m.num_vertices, m.num_triangles);
    if (rc == OB_OK && m.num_vertices) {
        mesh_publish(m.vertices, m.num_vertices, m.triangles, m.num_triangles * 3);
        write_state("mesh %u %u", m.num_vertices, m.num_triangles);
        printf("  filled mesh published\n");
    }
    if (api.confirm_edit) api.confirm_edit(edit, MESH_EDIT_FILL_HOLE, 1);
    if (api.destroy_edit) api.destroy_edit(&edit);
    return rc == OB_OK && m.num_vertices > 0;
}

/* session-level meshlization: closes holes, smooths, simplifies. This is what
 * CrealityScan runs before the mesh-editor tools (and why create_edit_mesh
 * returned MULTI_CALLED without it). */
static int process_mesh(void) {
    if (!g_sess || !api.mesh_default_cfg || !api.meshlize || !api.mesh_get) {
        printf("  meshlize: api unavailable\n");
        return 0;
    }
    MeshConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    if (api.mesh_default_cfg(g_sess, &cfg) != OB_OK) {
        cfg.compute_speed = 1;
        cfg.fill_hole_threshold = 30;
        cfg.export_format = 2;
    }
    if (g_mesh_closed >= 0) cfg.is_closed = g_mesh_closed ? 1 : 0;
    if (g_mesh_fill >= 0) cfg.fill_hole_threshold = g_mesh_fill;
    if (g_mesh_smooth >= 0) cfg.smooth_level = g_mesh_smooth;
    if (g_mesh_tris > 0) cfg.final_triangle_num = g_mesh_tris;
    printf("  meshlize closed=%d fill=%dmm smooth=%d tris=%d\n",
           (int)cfg.is_closed, cfg.fill_hole_threshold, cfg.smooth_level,
           cfg.final_triangle_num);

    ScanInfo info;
    memset(&info, 0, sizeof info);
    if (api.get_info && api.get_info(g_scan, &info) != OB_OK) {
        printf("  meshlize: no scan info\n");
        return 0;
    }
    uint32_t id = info.unique_id;
    ScanIndexs ids;
    ids.idx = &id;
    ids.idx_num = 1;

    g_edit_status = -2;
    OBScanStatus rc = api.meshlize(g_sess, (void *)progress_cb, &cfg,
                                   (void *)edit_status_cb, &ids);
    printf("  meshlize rc=0x%08x id=%u\n", (unsigned)rc, id);
    if (rc != OB_OK) return 0;
    if (!wait_edit(300)) { printf("  meshlize timeout\n"); return 0; }
    printf("  meshlize status=%ld\n", (long)g_edit_status);

    TriangleMesh m;
    memset(&m, 0, sizeof m);
    rc = api.mesh_get(g_sess, EDIT_OBJ_MESHLIZATION, &m);
    if (rc != OB_OK || !m.num_vertices) {
        printf("  meshlize mesh rc=0x%08x v=0\n", (unsigned)rc);
        return 0;
    }
    mesh_publish(m.vertices, m.num_vertices, m.triangles, m.num_triangles * 3);
    write_state("mesh %u %u", m.num_vertices, m.num_triangles);
    printf("  processed mesh v=%u tris=%u\n", m.num_vertices, m.num_triangles);
    return 1;
}

static void update_pose(void) {
    if (!g_scan) return;
    double d[16];
    memset(d, 0, sizeof d);
    if (api.get_reg_pose && api.get_reg_pose(g_scan, d) == OB_OK) {
        static double lr[3] = { 1e9, 1e9, 1e9 };
        if (fabs(d[3] - lr[0]) + fabs(d[7] - lr[1]) + fabs(d[11] - lr[2]) > 0.01 ||
            fabs(d[12] - lr[0]) + fabs(d[13] - lr[1]) + fabs(d[14] - lr[2]) > 0.01) {
            printf("  regpose d3,7,11=(%.3f %.3f %.3f) d12,13,14=(%.3f %.3f %.3f) "
                   "r0=(%.2f %.2f %.2f)\n",
                   d[3], d[7], d[11], d[12], d[13], d[14], d[0], d[1], d[2]);
            lr[0] = d[3] != 0 ? d[3] : d[12];
            lr[1] = d[7] != 0 ? d[7] : d[13];
            lr[2] = d[11] != 0 ? d[11] : d[14];
        }
    }
    if (!api.get_pose) return;
    if (g_pose_src >= 2) return;      /* a live per-frame pose wins; don't reset it */
    memset(d, 0, sizeof d);
    if (api.get_pose(g_scan, d) != OB_OK) return;
    for (int i = 0; i < 16; i++) g_pose[i] = (float)d[i];
    g_pose_valid = 1;
    g_pose_src = 1;
}

/* returns 1 only when the command file changed since the last call */
static int read_cmd(char *buf, int cap) {
    static FILETIME last = { 0, 0 };
    const char *p = getenv("HOST_CMD");
    if (!p) p = "host_cmd.txt";
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(p, GetFileExInfoStandard, &fad)) return 0;
    if (fad.ftLastWriteTime.dwLowDateTime == last.dwLowDateTime &&
        fad.ftLastWriteTime.dwHighDateTime == last.dwHighDateTime)
        return 0;
    last = fad.ftLastWriteTime;
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    size_t n = fread(buf, 1, cap - 1, f);
    fclose(f);
    buf[n] = 0;
    while (n && (buf[n-1] == '\n' || buf[n-1] == '\r' || buf[n-1] == ' ')) buf[--n] = 0;
    return 1;
}

static void apply_settings(void) {
    if (!g_scan) return;
    const char *path = "host_settings.txt";
    WIN32_FILE_ATTRIBUTE_DATA fad;
    static FILETIME last = { 0, 0 };
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return;
    if (fad.ftLastWriteTime.dwLowDateTime == last.dwLowDateTime &&
        fad.ftLastWriteTime.dwHighDateTime == last.dwHighDateTime) return;
    last = fad.ftLastWriteTime;

    FILE *f = fopen(path, "rb");
    if (!f) return;
    char line[160];
    int dmin = -1, dmax = -1, ir = -1, col = -1, laser = -1, light = -1,
        fill = -1, super = -1, acc = -1, fov = -1, fuse = -1;
    double voxel = -1.0;
    while (fgets(line, sizeof line, f)) {
        char key[64];
        double val = 0;
        if (sscanf(line, "%63s %lf", key, &val) != 2) continue;
        if (!strcmp(key, "depth_min")) dmin = (int)val;
        else if (!strcmp(key, "depth_max")) dmax = (int)val;
        else if (!strcmp(key, "ir_exp")) ir = (int)val;
        else if (!strcmp(key, "color_exp")) col = (int)val;
        else if (!strcmp(key, "laser")) laser = (int)val;
        else if (!strcmp(key, "light")) light = (int)val;
        else if (!strcmp(key, "fill")) fill = (int)val;
        else if (!strcmp(key, "super")) super = (int)val;
        else if (!strcmp(key, "accuracy")) acc = (int)val;
        else if (!strcmp(key, "fov")) fov = (int)val;
        else if (!strcmp(key, "fuse")) fuse = (int)val;
        else if (!strcmp(key, "scan_type")) g_mode_type = (int)val;
        else if (!strcmp(key, "voxel")) voxel = val;
        else if (!strcmp(key, "opt_voxel")) g_opt_voxel = val;
        else if (!strcmp(key, "close_mesh")) g_mesh_closed = (int)val;
        else if (!strcmp(key, "fill_mm")) g_mesh_fill = (int)val;
        else if (!strcmp(key, "smooth")) g_mesh_smooth = (int)val;
        else if (!strcmp(key, "tris")) g_mesh_tris = (int)val;
        else if (!strcmp(key, "mesh_out")) g_mesh_out = (int)val;
    }
    fclose(f);

    if (dmin >= 0 && dmax > dmin && api.cfg_depth) {
        g_depth_near = dmin;
        g_depth_far = dmax;
        printf("  settings depth %d..%d rc=0x%08x\n", dmin, dmax,
               (unsigned)api.cfg_depth(g_scan, dmin, dmax));
    }
    if (ir >= 0 && api.cfg_ir_exp)
        printf("  settings ir_exp %d rc=0x%08x\n", ir,
               (unsigned)api.cfg_ir_exp(g_scan, ir));
    if (col >= 0 && api.cfg_color_exp)
        printf("  settings color_exp %d rc=0x%08x\n", col,
               (unsigned)api.cfg_color_exp(g_scan, col));
    if (laser >= 0 && api.cfg_laser)
        printf("  settings laser %d rc=0x%08x\n", laser,
               (unsigned)api.cfg_laser(g_scan, laser));
    if (light >= 0 && api.cfg_light)
        printf("  settings light %d rc=0x%08x\n", light,
               (unsigned)api.cfg_light(g_scan, light));
    if (fill >= 0 && api.cfg_fill)
        printf("  settings fill %d rc=0x%08x\n", fill,
               (unsigned)api.cfg_fill(g_scan, fill));
    if (super >= 0) {
        g_mode_super = super;
        printf("  settings super_detail %d deferred to next scan\n", super);
    }

    if (acc >= 0 || fov >= 0 || fuse >= 0 || voxel >= 0) {
        g_mode_acc = acc; g_mode_fov = fov; g_mode_fuse = fuse; g_mode_voxel = voxel;
        printf("  settings mode deferred to next scan (acc=%d fov=%d fuse=%d voxel=%.2f)\n",
               acc, fov, fuse, voxel);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    CoInitializeEx(NULL, COINIT_MULTITHREADED);
    /* the SDK's frame colour path uses Media Foundation; without MFStartup the
     * work queue is uninitialised and RTWorkQ/msvproc fault (Unity does this) */
    {
        HMODULE mf = LoadLibraryA("mfplat.dll");
        if (mf) {
            typedef HRESULT (WINAPI *MFStartupFn)(ULONG, DWORD);
            MFStartupFn fs = (MFStartupFn)(void *)GetProcAddress(mf, "MFStartup");
            if (fs) {
                HRESULT hr = fs(0x00020070u, 0);
                printf("  MFStartup hr=0x%08x\n", (unsigned)hr);
            }
        }
    }
    int seconds = 20;
    const char *ply = "live.ply";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--drain") && i + 1 < argc) {
            const char *m = argv[++i];
            g_drain_inline = !strcmp(m, "inline");
            g_drain_queue = !strcmp(m, "queue");
        } else if (argv[i][0] != '-') {
            if (i == 1) seconds = atoi(argv[i]);
            else ply = argv[i];
        }
    }

    if (!api_load()) return 1;
    g_marker_test = getenv("MARKER_TEST") != NULL;
    g_hold_test = getenv("HOLD_TEST") != NULL;
    g_hold_release = getenv("HOLD_RELEASE") != NULL;
    g_hold_cloud = getenv("HOLD_CLOUD") != NULL;
    g_hold_scan_markers = getenv("SCAN_MARKERS") != NULL;
    g_hold_cycle = getenv("HOLD_CYCLE") != NULL;
    g_frame_cloud = getenv("FRAME_CLOUD") != NULL;
    { const char *rg = getenv("RAW_GATE");
      if (rg) g_raw_gate = atoi(rg);
      if (g_raw_gate < 50) g_raw_gate = 50; }
    if (getenv("RAW_FRAME")) g_raw_scan = 0;
    if (getenv("RAW_SCAN")) g_raw_scan = 1;
    if (getenv("CLOUD_ONLY")) g_cloud_only = 1;
    if (getenv("FRAME_MAIN")) g_frame_main = 1;
    if (getenv("FRAME_WAIT")) g_frame_wait = 1;
    if (getenv("INLINE_FRAME")) g_inline_frame = 1;
    else if (getenv("FRAME_DEFER")) g_inline_frame = 0;
    else g_inline_frame = 1;      /* the trace order works inline; defer is opt-in */
    if (getenv("FRAME_DEBUG")) g_frame_debug = 1;
    if (getenv("MODEL_OFF")) g_model_off = 1;
    if (getenv("LITE")) g_lite = 1;
    if (getenv("DATA_DUMP")) g_data_dump = 1;
    { const char *rd = getenv("RAW_DELAY");
      if (rd) g_raw_delay = atoi(rd);
      const char *re = getenv("RAW_EVERY");
      if (re) g_raw_every = atoi(re);
      if (g_raw_every < 1) g_raw_every = 1;
      const char *rq = getenv("RAW_QUERY_MS");
      if (rq) g_raw_query_ms = atoi(rq);
      if (g_raw_query_ms < 33) g_raw_query_ms = 33; }
    { const char *af = getenv("HOLD_ARM_FUSE");
      if (af) g_hold_arm_fuse = atoi(af); }
    if (g_hold_test) {
        AddVectoredExceptionHandler(1, fault_handler);
        printf("  hold test: %s, query at +0/+250/+1000/+3000/+8000/+15000 ms"
               " (release=%d cloud=%d scan_markers=%d)\n",
               g_hold_cycle ? "fresh frame per delay" : "one frame",
               g_hold_release, g_hold_cloud, g_hold_scan_markers);
    }
    if (getenv("MARKER_NOPOLL")) g_marker_poll = 0;
    if (!acc_init()) { fprintf(stderr, "accumulator alloc failed\n"); return 1; }
    g_shm_ok = shm_open();
    if (g_shm_ok) printf("  publishing to %s\n", SHM_NAME);
    if (raw_open()) printf("  raw feed mapping %s\n", RAW_NAME);
    if (img_open()) printf("  image mapping %s\n", IMG_NAME);
    if (g_raw_view && !g_raw_scan) {
        g_frame_done = CreateEventA(NULL, FALSE, FALSE, NULL);
        if (!g_frame_main && !g_inline_frame) {
            g_frame_evt = CreateEventA(NULL, FALSE, FALSE, NULL);
            if (g_frame_evt && g_frame_done)
                g_frame_thread = CreateThread(NULL, 0, frame_worker, NULL, 0, NULL);
        }
        if (!g_frame_thread) printf("  frame worker failed to start\n");
    }
    if (mesh_open()) printf("  mesh mapping %s\n", MESH_NAME);
    InitializeCriticalSection(&g_lock);

    const char *base = getenv("SCAN_BASE");
    if (!base) base = "C:\\Program Files\\CrealityScan\\CrealityScan_Data\\StreamingAssets";

    char logs[MAX_PATH];
    snprintf(logs, sizeof logs, "%s\\..\\..\\logs", base);

    ContextConfig cc = { base, logs, logs, logs, logs };
    void *ctx = NULL;
    if (api.context_create(&ctx, &cc) != OB_OK) { printf("context_create failed\n"); return 1; }
    printf("  context_create                ok\n");

    void *dev = NULL;
    if (api.get_device_management(ctx, &dev) != OB_OK) return 1;

    dev_listener.fn = on_device_msg;
    data_listener.fn = on_data_msg;
    proc_listener.fn = on_proc_msg;
    api.add_device_listener(dev, &dev_listener);
    api.add_data_listener(ctx, &data_listener);
    api.add_process_listener(ctx, &proc_listener);

    SessionConfig sc = { logs, "standalone", 0 };
    if (api.create_session(ctx, &sc, &g_sess) != OB_OK) { printf("create_session failed\n"); return 1; }
    printf("  create_session                ok\n");

    if (!new_scan()) { printf("create/preview/start failed\n"); return 1; }
    printf("  scan + preview + start        ok\n");

    HANDLE th = NULL;
    if (g_drain_queue) th = CreateThread(NULL, 0, consumer_thread, NULL, 0, NULL);

    DWORD t0 = GetTickCount();
    if (seconds <= 0) {
        printf("  running until 'q' or Ctrl+C (drain=%s)\n",
               g_drain_inline ? "inline" : g_drain_queue ? "queue" : "none");
        signal(SIGINT, on_sigint);
    }
    char last_cmd[64] = "";
    { char dummy[64]; read_cmd(dummy, sizeof dummy); }   /* ignore a stale command file */
    int last_scanned = -1; (void)last_scanned;
    DWORD last_change = GetTickCount();
    while (!g_stop &&
           (seconds <= 0 || (GetTickCount() - t0) < (DWORD)seconds * 1000)) {
        if (seconds <= 0 && _kbhit()) {
            int ch = _getch();
            if (ch == 'q' || ch == 'Q' || ch == 27) break;
        }

        /* command file: start | stop | reset | finish | fillholes | quit */
        char cmd[64];
        if (read_cmd(cmd, sizeof cmd)) {
            strncpy(last_cmd, cmd, sizeof last_cmd - 1);
            printf("  cmd: %s\n", cmd);
            if (!strcmp(cmd, "stop")) { api.pause(g_scan, 0); g_started = 0; }
            else if (!strcmp(cmd, "start")) { if (!g_started) start_scan(g_scan); }
            else if (!strcmp(cmd, "reset")) { printf("  reset -> %d\n", new_scan()); }
            else if (!strcmp(cmd, "finish") || !strcmp(cmd, "fuse")) {
                printf("  finish -> %d\n", finish_scan());
            }
            else if (!strcmp(cmd, "fillholes")) {
                printf("  fillholes -> %d\n", fill_holes());
            }
            else if (!strcmp(cmd, "quit")) { g_stop = 1; }
        }

        ScanInfo info;
        memset(&info, 0, sizeof info);
        int has_info = 0;
        if (!g_lite && api.get_info && api.get_info(g_scan, &info) == OB_OK)
            has_info = 1;
        static uint32_t last_model = 0;
        if (acc_n != last_model) { last_model = acc_n; last_change = GetTickCount(); g_growth_ts = last_change; }
        static DWORD last_pose = 0;
        DWORD nowp = GetTickCount();
        if (!g_lite && nowp - last_pose >= 100) { last_pose = nowp; update_pose(); }
        apply_settings();
        /* raw feed: borrow one frame every RAW_GATE ms, query + release it */
        if (g_raw_view && g_raw_scan) {
            static DWORD last_raw_req = 0;
            DWORD nowr = GetTickCount();
            if (nowr - last_raw_req >= (DWORD)g_raw_gate) {
                last_raw_req = nowr;
                PointClouds pc;
                memset(&pc, 0, sizeof pc);
                uint64_t q0 = GetTickCount64();
                OBScanStatus rrc = api.raw_cloud ? api.raw_cloud(g_scan, &pc) : -1;
                g_raw_ms = (LONG)(GetTickCount64() - q0);
                if (rrc == OB_OK && pc.num_points) raw_publish(&pc);
            }
        } else if (g_raw_view && !g_inline_frame) {
            static DWORD last_raw_req = 0;
            DWORD nowr = GetTickCount();
            if (g_frame_main) {
                void *f = (void *)InterlockedExchangePointer(
                    (PVOID volatile *)&g_mbox, NULL);
                if (f) {
                    worker_frame(f);
                    SetEvent(g_frame_done);   /* release the notifier */
                }
            }
            if (!g_mbox && !g_want_frame &&
                (g_raw_miss || nowr - last_raw_req >= (DWORD)g_raw_gate)) {
                last_raw_req = nowr;
                InterlockedExchange(&g_want_frame, 1);
            }
        }
        hold_probe();

        static DWORD last_cloud = 0;
        DWORD nowc = GetTickCount();
        ColorClouds c;
        uint32_t real = 0;
        char bbox[64];
        memset(&c, 0, sizeof c);
        memset(bbox, 0, sizeof bbox);
        if (nowc - last_cloud >= 250 && !g_model_off && !g_lite) {   /* the app reads ~4 Hz; faster stalls fusion */
            last_cloud = nowc;
            if (api.get_cloud(g_scan, &c, bbox, &real) == OB_OK &&
                c.num_points && c.points && c.colors) {
                acc_add((const float *)c.points, (const uint8_t *)c.colors, c.num_points);
                if (api.release_cloud(g_scan) != OB_OK) InterlockedIncrement(&g_rel_fail);
            }
        }
        if (g_shm_ok) shm_publish();
        static DWORD last = 0;
        DWORD now = GetTickCount();
        if (now - last >= 1000) {
            last = now;
            uint64_t shm_seq = 0;
            if (g_shm_ok) memcpy(&shm_seq, g_view + 24, 8);
            int track_ok = g_started && (now - last_change) < 1500;
            printf("  t=%2us delta=%-5u model=%-7u frames=%-5ld scanned=%-5d %s "
                   "relfail=%-3ld raw=%-3ldms/%ld imgs=%ld shm=%llu\n",
                   (now - t0) / 1000, c.num_points, acc_n,
                   (long)g_frames, has_info ? info.scanned_frame_num : -1,
                   track_ok ? "TRACK" : "STALL",
                   (long)g_rel_fail, (long)g_raw_ms, (long)g_raw_n,
                   (long)g_images, (unsigned long long)shm_seq);
            write_state("%s %u", g_started ? "scanning" : "stopped", acc_n);
            if (g_hold_scan_markers && api.scan_markers) {
                Markers sm;
                memset(&sm, 0, sizeof sm);
                unsigned src = 0;
                int sr = guarded_call((CallOutFn)api.scan_markers, g_scan, &sm, &src);
                printf("  scan markers %s rc=0x%08x n=%u pts=%p nrm=%p rad=%p\n",
                       sr == 1 ? "ok" : sr == 0 ? "FAULT" : "nosym", src,
                       sm.num_points, sm.points, sm.normals, (void *)sm.radius);
                if (sr == 1 && src == 0 && sm.num_points > 0 &&
                    sm.num_points < 4096 && sm.points) {
                    float p0[4] = { 0, 0, 0, 0 };
                    memcpy(p0, sm.points, sizeof p0);
                    printf("    marker0 (%.4f %.4f %.4f i=%.2f) radius=%.4f\n",
                           p0[0], p0[1], p0[2], p0[3],
                           sm.radius ? sm.radius[0] : -1.0f);
                }
            }
            fflush(stdout);
        }
        Sleep(30);
    }

    api.pause(g_scan, 0);
    InterlockedExchange(&g_stop, 1);
    if (th) { WaitForSingleObject(th, 2000); CloseHandle(th); }
    if (g_frame_evt) SetEvent(g_frame_evt);
    if (g_frame_thread) {
        WaitForSingleObject(g_frame_thread, 2000);
        CloseHandle(g_frame_thread);
    }

    write_ply(ply);
    printf("  wrote %s (%u points)\n", ply, acc_n);
    return 0;
}
