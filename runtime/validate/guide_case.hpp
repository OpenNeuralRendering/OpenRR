// SPDX-License-Identifier: GPL-3.0-or-later
// ONR_VALIDATE_GUIDES=<case>: guides that do not cover the render. ONR_VALIDATE_GUIDES_PAD=1: the same texels in textures
// of the render size, zeros where the small ones end; both must give the same hashes. The first five guides are the
// albedos, the normals, the depth and the motion vectors.
//   s1, s4: the five 1 / 4 texels smaller       hg: the five at half size      ha: the albedos at half size
//   a1: the albedos 1x1 black  n1: the normals 1x1 black  m1: the motion vectors 1x1 black
//   c1: the colour one texel smaller            o1: the five from (1, 1)       oo: the motion vectors from past their end
//   all: every guide one texel smaller
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

struct GuideCase {
    uint32_t w[8], h[8], step[8], x[8]{}, y[8]{};
    bool on, pad;

    GuideCase(uint32_t rw, uint32_t rh) {
        const char* e = getenv("ONR_VALIDATE_GUIDES");
        const std::string c = e ? e : "";
        on = e != nullptr, pad = on && getenv("ONR_VALIDATE_GUIDES_PAD");
        for (int i = 0; i < 8; ++i) {
            w[i] = rw, h[i] = rh, step[i] = 1;
            const bool five = i && i != 4 && i != 7, albedo = i == 1 || i == 2;
            if ((c == "s1" && five) || (c == "c1" && !i) || c == "all") --w[i], --h[i];
            if (c == "s4" && five) w[i] -= 4, h[i] -= 4;
            if ((c == "a1" && albedo) || (c == "n1" && i == 3) || (c == "m1" && i == 6)) w[i] = h[i] = 1, step[i] = 0;
            if ((c == "ha" && albedo) || (c == "hg" && five)) w[i] /= 2, h[i] /= 2, step[i] = 2;
            if (c == "o1" && five) x[i] = y[i] = 1;
            if (c == "oo" && i == 6) x[i] = rw + 5, y[i] = 3;
        }
    }
    // the texture's size and subrect
    uint32_t tw(int i, uint32_t rw) const { return pad ? rw : w[i]; }
    uint32_t th(int i, uint32_t rh) const { return pad ? rh : h[i]; }
    uint32_t ox(int i) const { return pad ? 0 : x[i]; }
    uint32_t oy(int i) const { return pad ? 0 : y[i]; }
    // texel (u, v) of the texture from the scene's guide of rw texels a row
    void texel(int i, uint32_t u, uint32_t v, const uint8_t* scene, uint32_t rw, uint32_t bpp, void* to) const {
        if (pad) u += x[i], v += y[i];
        if (step[i] && u < w[i] && v < h[i]) memcpy(to, scene + (size_t(v) * step[i] * rw + size_t(u) * step[i]) * bpp, bpp);
        else memset(to, 0, bpp);
    }
};
