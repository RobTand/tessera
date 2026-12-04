// Prints "<backend> <wgps> <alu> <m> <splits>" for the dense W4A16 and W4A8 gate/up plan (N=1408, G=256, L=12).
// Capacity comes from the planner's own blocks_per_wgp, over every occupancy a wave32 kernel can report.
#include "rdna_regdirect.cuh"
#include "rdna_regdirect_bf16.cuh"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

int main(int, char** argv) {
    namespace w8 = tessera::rdna::regdirect;
    namespace w16 = tessera::rdna::regdirect_bf16;
    for (int wgps : {20, 32}) {
        bool gfx11 = wgps == 20;
        for (int alu = 3; alu <= 16; ++alu) {
            int bytes8 = w8::lds_bytes(12, 1, gfx11, false), bytes16 = w16::table_bytes(12, 1);
            int cap8 = wgps * w8::blocks_per_wgp(alu, 65536, bytes8), cap16 = w16::resident_workgroups(alu, wgps, 65536, 12, 1);
            for (char** m = argv + 1; *m; ++m) {
                int rows = std::atoi(*m);
                std::printf("w4a8 %d %d %d %d\n", wgps, alu, rows,
                            w8::launch_shape(1408, rows, 1, 2, 256, 0, false, cap8, wgps, bytes8, gfx11, false).splits);
                std::printf("w4a16 %d %d %d %d\n", wgps, alu, rows,
                            w16::launch_shape(1408, rows, 1, 2, 256, 0, false, cap16, wgps, bytes16, gfx11).splits);
            }
        }
    }
}
