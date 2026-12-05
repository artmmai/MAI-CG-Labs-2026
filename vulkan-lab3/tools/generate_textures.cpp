#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int S = 512; 
constexpr float pi = 3.14159265358979f;

using Field = std::vector<float>;

Field makeField(float value = 0.0f) { return Field(size_t(S) * S, value); }

inline size_t at(int x, int y) { return size_t(y) * S + size_t(x); }

struct Rgb {
	float r, g, b;
};

struct Image {
	Field r = makeField();
	Field g = makeField();
	Field b = makeField();

	void set(int x, int y, const Rgb& c) {
		r[at(x, y)] = c.r;
		g[at(x, y)] = c.g;
		b[at(x, y)] = c.b;
	}
};

inline float clamp01(float v) { return std::min(std::max(v, 0.0f), 1.0f); }
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
inline Rgb lerp(const Rgb& a, const Rgb& b, float t) {
	return {lerp(a.r, b.r, t), lerp(a.g, b.g, t), lerp(a.b, b.b, t)};
}
inline Rgb operator*(const Rgb& c, float s) { return {c.r * s, c.g * s, c.b * s}; }

uint32_t crc32(const uint8_t* data, size_t size, uint32_t crc = 0xFFFFFFFFu) {
	static const std::array<uint32_t, 256> table = [] {
		std::array<uint32_t, 256> t{};
		for (uint32_t n = 0; n < 256; ++n) {
			uint32_t c = n;
			for (int k = 0; k < 8; ++k) {
				c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
			}
			t[n] = c;
		}
		return t;
	}();

	for (size_t i = 0; i < size; ++i) {
		crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
	}
	return crc;
}

void putU32(std::vector<uint8_t>& out, uint32_t v) {
	out.push_back(uint8_t(v >> 24));
	out.push_back(uint8_t(v >> 16));
	out.push_back(uint8_t(v >> 8));
	out.push_back(uint8_t(v));
}


void putChunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
	putU32(out, uint32_t(data.size()));

	std::vector<uint8_t> body(type, type + 4);
	body.insert(body.end(), data.begin(), data.end());
	out.insert(out.end(), body.begin(), body.end());

	putU32(out, crc32(body.data(), body.size()) ^ 0xFFFFFFFFu);
}


bool writePng(const std::string& path, int width, int height, int channels,
              const std::vector<uint8_t>& pixels) {
	
	std::vector<uint8_t> raw;
	raw.reserve(size_t(height) * (size_t(width) * channels + 1));
	for (int y = 0; y < height; ++y) {
		raw.push_back(0);
		const uint8_t* row = pixels.data() + size_t(y) * width * channels;
		raw.insert(raw.end(), row, row + size_t(width) * channels);
	}

	
	std::vector<uint8_t> zlib = {0x78, 0x01};
	size_t position = 0;
	do {
		const size_t length = std::min<size_t>(65535, raw.size() - position);
		const bool last = position + length == raw.size();

		zlib.push_back(last ? 1 : 0);
		zlib.push_back(uint8_t(length & 0xFF));
		zlib.push_back(uint8_t(length >> 8));
		zlib.push_back(uint8_t(~length & 0xFF));
		zlib.push_back(uint8_t((~length >> 8) & 0xFF));
		zlib.insert(zlib.end(), raw.begin() + long(position), raw.begin() + long(position + length));
		position += length;
	} while (position < raw.size());

	uint32_t a = 1;
	uint32_t b = 0;
	for (uint8_t byte : raw) {
		a = (a + byte) % 65521u;
		b = (b + a) % 65521u;
	}
	putU32(zlib, (b << 16) | a);

	std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

	std::vector<uint8_t> header;
	putU32(header, uint32_t(width));
	putU32(header, uint32_t(height));
	header.push_back(8);                          
	header.push_back(channels == 3 ? 2 : 0);      
	header.push_back(0);                          
	header.push_back(0);                          
	header.push_back(0);                          
	putChunk(png, "IHDR", header);
	putChunk(png, "IDAT", zlib);
	putChunk(png, "IEND", {});

	std::ofstream file(path, std::ios::binary);
	if (!file) {
		return false;
	}
	file.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
	return bool(file);
}

std::filesystem::path output_directory = "textures";

uint8_t toByte(float v) { return uint8_t(clamp01(v) * 255.0f + 0.5f); }

void saveRgb(const std::string& name, const Image& image) {
	std::vector<uint8_t> pixels(size_t(S) * S * 3);
	for (size_t i = 0; i < size_t(S) * S; ++i) {
		pixels[i * 3 + 0] = toByte(image.r[i]);
		pixels[i * 3 + 1] = toByte(image.g[i]);
		pixels[i * 3 + 2] = toByte(image.b[i]);
	}
	const std::string path = (output_directory / name).string();
	if (!writePng(path, S, S, 3, pixels)) {
		std::cerr << "Cannot write " << path << '\n';
		std::exit(1);
	}
}

void saveGray(const std::string& name, const Field& field) {
	std::vector<uint8_t> pixels(size_t(S) * S);
	for (size_t i = 0; i < pixels.size(); ++i) {
		pixels[i] = toByte(field[i]);
	}
	const std::string path = (output_directory / name).string();
	if (!writePng(path, S, S, 1, pixels)) {
		std::cerr << "Cannot write " << path << '\n';
		std::exit(1);
	}
}


Field perlin(int res_y, int res_x, uint32_t seed) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * pi);

	const int w = res_x + 1;
	const int h = res_y + 1;
	std::vector<float> gx(size_t(w) * h);
	std::vector<float> gy(size_t(w) * h);
	for (int iy = 0; iy < h; ++iy) {
		for (int ix = 0; ix < w; ++ix) {
			const float a = angle_dist(rng);
			gx[size_t(iy) * w + ix] = std::cos(a);
			gy[size_t(iy) * w + ix] = std::sin(a);
		}
	}
	for (int ix = 0; ix < w; ++ix) {
		gx[size_t(res_y) * w + ix] = gx[size_t(ix)];
		gy[size_t(res_y) * w + ix] = gy[size_t(ix)];
	}
	for (int iy = 0; iy < h; ++iy) {
		gx[size_t(iy) * w + res_x] = gx[size_t(iy) * w];
		gy[size_t(iy) * w + res_x] = gy[size_t(iy) * w];
	}

	const auto fade = [](float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
	const auto corner = [&](int iy, int ix, float dy, float dx) {
		return gx[size_t(iy) * w + ix] * dx + gy[size_t(iy) * w + ix] * dy;
	};

	Field out = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const float py = float(y) * float(res_y) / float(S);
			const float px = float(x) * float(res_x) / float(S);
			const int y0 = int(py);
			const int x0 = int(px);
			const float fy = py - float(y0);
			const float fx = px - float(x0);

			const float n_a = corner(y0, x0, fy, fx);
			const float n_b = corner(y0, x0 + 1, fy, fx - 1.0f);
			const float n_c = corner(y0 + 1, x0, fy - 1.0f, fx);
			const float n_d = corner(y0 + 1, x0 + 1, fy - 1.0f, fx - 1.0f);

			const float u = fade(fx);
			const float v = fade(fy);
			out[at(x, y)] = lerp(lerp(n_a, n_b, u), lerp(n_c, n_d, u), v) * 1.4f;
		}
	}
	return out;
}



Field fbm(int res_y, int res_x, uint32_t seed, int octaves = 5) {
	Field total = makeField();
	float amplitude = 1.0f;
	float norm = 0.0f;
	for (int o = 0; o < octaves; ++o) {
		const Field layer = perlin(res_y << o, res_x << o, seed + 17u * uint32_t(o));
		for (size_t i = 0; i < total.size(); ++i) {
			total[i] += amplitude * layer[i];
		}
		norm += amplitude;
		amplitude *= 0.5f;
	}
	for (float& v : total) {
		v /= norm;
	}
	return total;
}


Field gaussianBlur(const Field& source, float sigma) {
	const int radius = int(std::ceil(3.0f * sigma));
	std::vector<float> kernel(size_t(2 * radius + 1));
	float sum = 0.0f;
	for (int i = -radius; i <= radius; ++i) {
		kernel[size_t(i + radius)] = std::exp(-float(i * i) / (2.0f * sigma * sigma));
		sum += kernel[size_t(i + radius)];
	}
	for (float& k : kernel) {
		k /= sum;
	}

	Field horizontal = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			float acc = 0.0f;
			for (int i = -radius; i <= radius; ++i) {
				acc += kernel[size_t(i + radius)] * source[at(std::clamp(x + i, 0, S - 1), y)];
			}
			horizontal[at(x, y)] = acc;
		}
	}

	Field result = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			float acc = 0.0f;
			for (int i = -radius; i <= radius; ++i) {
				acc += kernel[size_t(i + radius)] * horizontal[at(x, std::clamp(y + i, 0, S - 1))];
			}
			result[at(x, y)] = acc;
		}
	}
	return result;
}



template <class F>
void forEachNearSegment(float x0, float y0, float x1, float y1, float half_width, F&& f) {
	const int min_x = std::max(0, int(std::floor(std::min(x0, x1) - half_width - 1.0f)));
	const int max_x = std::min(S - 1, int(std::ceil(std::max(x0, x1) + half_width + 1.0f)));
	const int min_y = std::max(0, int(std::floor(std::min(y0, y1) - half_width - 1.0f)));
	const int max_y = std::min(S - 1, int(std::ceil(std::max(y0, y1) + half_width + 1.0f)));

	const float dx = x1 - x0;
	const float dy = y1 - y0;
	const float length_squared = dx * dx + dy * dy;

	for (int y = min_y; y <= max_y; ++y) {
		for (int x = min_x; x <= max_x; ++x) {
			const float px = float(x) + 0.5f;
			const float py = float(y) + 0.5f;
			const float t = length_squared > 0.0f
			                    ? clamp01(((px - x0) * dx + (py - y0) * dy) / length_squared)
			                    : 0.0f;
			const float cx = x0 + t * dx;
			const float cy = y0 + t * dy;
			if ((px - cx) * (px - cx) + (py - cy) * (py - cy) <= half_width * half_width) {
				f(x, y);
			}
		}
	}
}





void bricks() {
	const Field grain = fbm(8, 8, 11, 4);
	const Field fine = perlin(64, 64, 5);

	const int brick_w = 128;
	const int brick_h = 64;
	const int mortar = 6;
	const int rows = S / brick_h;
	const int columns = S / brick_w;

	
	std::mt19937 rng(3);
	std::uniform_real_distribution<float> tone_dist(0.75f, 1.15f);
	std::vector<float> tone(size_t(rows) * columns);
	for (float& t : tone) {
		t = tone_dist(rng);
	}

	Image albedo;
	Field spec = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const int row = y / brick_h;
			const int shifted = x + (row % 2) * (brick_w / 2); 
			const int bx = shifted % brick_w;
			const int by = y % brick_h;
			const bool is_mortar = bx < mortar || by < mortar;

			const float g = grain[at(x, y)];
			const float f = fine[at(x, y)];
			const float brick_tone = tone[size_t(row) * columns + size_t((shifted / brick_w) % columns)];

			if (is_mortar) {
				albedo.set(x, y, Rgb{0.66f, 0.64f, 0.60f} * (0.88f + 0.18f * f));
				spec[at(x, y)] = 0.02f;
			} else {
				albedo.set(x, y, Rgb{0.62f, 0.27f, 0.19f} * (brick_tone * (0.85f + 0.25f * g + 0.08f * f)));
				spec[at(x, y)] = 0.25f * (0.6f + 0.8f * (0.5f + 0.5f * g));
			}
		}
	}

	saveRgb("bricks_albedo.png", albedo);
	saveGray("bricks_specular.png", spec);
}

void wood() {
	
	const Field grain_a = fbm(2, 40, 21, 4);
	const Field grain_b = perlin(1, 96, 4);

	const int plank_w = 128;
	std::mt19937 rng(8);
	std::uniform_real_distribution<float> shade_dist(0.8f, 1.15f);
	std::uniform_int_distribution<int> joint_dist(0, S - 1);
	std::array<float, 4> shade{};
	std::array<int, 4> joint{};
	for (int i = 0; i < 4; ++i) {
		shade[size_t(i)] = shade_dist(rng);
	}
	for (int i = 0; i < 4; ++i) {
		joint[size_t(i)] = joint_dist(rng); 
	}

	const Rgb light{0.66f, 0.44f, 0.24f};
	const Rgb dark{0.40f, 0.24f, 0.12f};

	Image albedo;
	Field spec = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const size_t plank = size_t(x / plank_w);
			const float grain = grain_a[at(x, y)] * 0.5f + 0.5f * grain_b[at(x, y)];
			
			const float rings = 0.5f + 0.5f * std::sin(2.0f * pi * float(x) * 22.0f / float(S) + 5.0f * grain);

			const bool gap = (x % plank_w) < 3 || std::abs(y - joint[plank]) < 2;
			if (gap) {
				albedo.set(x, y, Rgb{0.06f, 0.04f, 0.03f});
				spec[at(x, y)] = 0.0f;
			} else {
				const float t = clamp01(0.35f + 0.45f * rings * 0.6f + 0.2f * grain);
				albedo.set(x, y, lerp(dark, light, t) * shade[plank]);
				spec[at(x, y)] = 0.55f * (0.7f + 0.5f * rings); 
			}
		}
	}

	saveRgb("wood_albedo.png", albedo);
	saveGray("wood_specular.png", spec);
}

void marble() {
	const Field turbulence = fbm(3, 3, 31, 6);
	const Field fine = perlin(48, 48, 2);

	const Rgb white{0.93f, 0.93f, 0.90f};
	const Rgb gray{0.22f, 0.28f, 0.26f};

	Image albedo;
	Field spec = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const float wave = std::sin(2.0f * pi * (float(x) / S * 2.0f + float(y) / S) +
			                             7.0f * turbulence[at(x, y)]);
			const float vein = std::pow(1.0f - std::abs(wave), 7.0f);

			albedo.set(x, y, lerp(white, gray, clamp01(vein * 0.9f)) * (0.94f + 0.06f * fine[at(x, y)]));
			spec[at(x, y)] = 0.9f - 0.35f * vein; 
		}
	}

	saveRgb("marble_albedo.png", albedo);
	saveGray("marble_specular.png", spec);
}

void lava() {
	const Field n = fbm(4, 4, 41, 6);            
	const Field glow_noise = fbm(6, 6, 57, 4);
	const Field rock_noise = fbm(10, 10, 77, 5);

	
	Field crack = makeField();
	Field heat = makeField();
	for (size_t i = 0; i < crack.size(); ++i) {
		const float k = n[i] / 0.075f;
		crack[i] = std::exp(-k * k);
		heat[i] = clamp01(crack[i] * (0.55f + 0.9f * (0.5f + 0.5f * glow_noise[i])));
	}
	const Field halo = gaussianBlur(heat, 5.0f);

	Image albedo;
	Image emissive;
	Field spec = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const size_t i = at(x, y);
			const float rock = 0.5f + 0.5f * rock_noise[i];

			albedo.set(x, y, lerp(Rgb{0.20f, 0.17f, 0.16f} * (0.45f + 0.9f * rock),
			                      Rgb{0.05f, 0.01f, 0.0f}, crack[i]));

			
			const float h = heat[i];
			const Rgb glow{h, std::pow(h, 1.8f) * 0.55f, std::pow(h, 5.0f) * 0.12f};
			emissive.set(x, y, Rgb{std::max(glow.r, 0.35f * halo[i]),
			                       std::max(glow.g, 0.35f * halo[i] * 0.3f),
			                       std::max(glow.b, 0.35f * halo[i] * 0.05f)});

			spec[i] = 0.3f * (0.4f + 0.8f * rock) * (1.0f - crack[i]);
		}
	}

	saveRgb("lava_albedo.png", albedo);
	saveRgb("lava_emissive.png", emissive);
	saveGray("lava_specular.png", spec);
}

void circuit() {
	std::mt19937 rng(5);
	const auto random_int = [&](int low, int high) {
		return std::uniform_int_distribution<int>(low, high)(rng);
	};

	
	Image albedo;
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			albedo.set(x, y, Rgb{24.0f, 30.0f, 40.0f} * (1.0f / 255.0f));
		}
	}
	for (int gy = 0; gy < S; gy += 128) {
		for (int gx = 0; gx < S; gx += 128) {
			const float tone = float(random_int(26, 43));
			const Rgb color = Rgb{tone, tone + 6.0f, tone + 16.0f} * (1.0f / 255.0f);
			for (int y = gy + 2; y <= gy + 125; ++y) {
				for (int x = gx + 2; x <= gx + 125; ++x) {
					albedo.set(x, y, color);
				}
			}
		}
	}

	
	Field line = makeField();   
	const int cell = 32;
	const int n = S / cell;
	const Rgb copper = Rgb{70.0f, 52.0f, 30.0f} * (1.0f / 255.0f);
	const Rgb pad = Rgb{90.0f, 70.0f, 40.0f} * (1.0f / 255.0f);

	for (int trace = 0; trace < 46; ++trace) {
		int x = random_int(1, n - 2);
		int y = random_int(1, n - 2);
		bool horizontal = random_int(0, 1) == 1;

		std::vector<std::array<float, 2>> points = {{float(x * cell), float(y * cell)}};
		const int steps = random_int(3, 7);
		for (int s = 0; s < steps; ++s) {
			const int step = random_int(1, 4) * (random_int(0, 1) == 1 ? 1 : -1);
			if (horizontal) {
				x = std::clamp(x + step, 1, n - 2);
			} else {
				y = std::clamp(y + step, 1, n - 2);
			}
			points.push_back({float(x * cell), float(y * cell)});
			horizontal = !horizontal;
		}

		for (size_t p = 0; p + 1 < points.size(); ++p) {
			forEachNearSegment(points[p][0], points[p][1], points[p + 1][0], points[p + 1][1], 3.5f,
			                   [&](int px, int py) { albedo.set(px, py, copper); });
			forEachNearSegment(points[p][0], points[p][1], points[p + 1][0], points[p + 1][1], 1.5f,
			                   [&](int px, int py) { line[at(px, py)] = 1.0f; });
		}
		for (const auto& end : {points.front(), points.back()}) {
			forEachNearSegment(end[0], end[1], end[0], end[1], 8.0f,
			                   [&](int px, int py) { albedo.set(px, py, pad); });
			forEachNearSegment(end[0], end[1], end[0], end[1], 6.0f,
			                   [&](int px, int py) { line[at(px, py)] = 1.0f; });
		}
	}

	
	const Field bloom = gaussianBlur(line, 4.0f);
	const Field pulse_noise = perlin(6, 6, 91);
	const Field metal_noise = perlin(24, 24, 13);

	Image emissive;
	Field spec = makeField();
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const size_t i = at(x, y);
			const float pulse = 0.65f + 0.35f * (0.5f + 0.5f * pulse_noise[i]);
			const float strength = clamp01(line[i] * pulse + 0.7f * bloom[i]);
			emissive.set(x, y, Rgb{0.05f, 0.85f, 1.0f} * strength);

			spec[i] = line[i] > 0.1f ? 0.25f : 0.75f * (0.8f + 0.4f * metal_noise[i]);
		}
	}

	saveRgb("circuit_albedo.png", albedo);
	saveRgb("circuit_emissive.png", emissive);
	saveGray("circuit_specular.png", spec);
}


const char* glyph(char c) {
	switch (c) {
	case 'A': return ".###.#...##...#######...##...##...#";
	case 'B': return "####.#...##...#####.#...##...#####.";
	case 'C': return ".###.#...##....#....#....#...#.###.";
	case 'D': return "####.#...##...##...##...##...#####.";
	case 'E': return "######....#....####.#....#....#####";
	case 'F': return "######....#....####.#....#....#....";
	case 'G': return ".###.#...##....#.####...##...#.###.";
	case 'H': return "#...##...##...#######...##...##...#";
	case '1': return "..#...##....#....#....#....#...###.";
	case '2': return ".###.#...#....#...#...#...#...#####";
	case '3': return ".###.#...#....#..##.....##...#.###.";
	case '4': return "...#...##..#.#.#..#######...#....#.";
	case '5': return "######....####.....#....##...#.###.";
	case '6': return "..##..#...#....####.#...##...#.###.";
	case '7': return "#####....#...#...#...#....#....#...";
	case '8': return ".###.#...##...#.###.#...##...#.###.";
	default: return "...................................";
	}
}

void drawGlyph(Image& image, char c, int left, int top, int scale, const Rgb& color) {
	const char* rows = glyph(c);
	for (int gy = 0; gy < 7; ++gy) {
		for (int gx = 0; gx < 5; ++gx) {
			if (rows[gy * 5 + gx] != '#') {
				continue;
			}
			for (int dy = 0; dy < scale; ++dy) {
				for (int dx = 0; dx < scale; ++dx) {
					const int x = left + gx * scale + dx;
					const int y = top + gy * scale + dy;
					if (x >= 0 && x < S && y >= 0 && y < S) {
						image.set(x, y, color);
					}
				}
			}
		}
	}
}




void uvgrid() {
	Image albedo;
	for (int y = 0; y < S; ++y) {
		for (int x = 0; x < S; ++x) {
			const float u = float(x) / float(S - 1);
			const float v = float(y) / float(S - 1);
			const float checker = float(((x / 64) + (y / 64)) % 2);
			albedo.set(x, y, Rgb{u, v, 0.35f} * (0.78f + 0.22f * checker));
		}
	}

	for (int k = 0; k < S; k += 64) { 
		for (int t = 0; t < S; ++t) {
			for (int w = 0; w < 2; ++w) {
				if (k + w < S) {
					albedo.set(k + w, t, Rgb{1, 1, 1});
					albedo.set(t, k + w, Rgb{1, 1, 1});
				}
			}
		}
	}

	for (int r = 0; r < 8; ++r) {
		for (int c = 0; c < 8; ++c) {
			drawGlyph(albedo, char('A' + c), c * 64 + 8, r * 64 + 8, 3, Rgb{0, 0, 0});
			drawGlyph(albedo, char('1' + r), c * 64 + 8 + 5 * 3 + 3, r * 64 + 8, 3, Rgb{0, 0, 0});
		}
	}

	saveRgb("uvgrid_albedo.png", albedo);
}



void fractal() {
	const double center_x = -0.74364;
	const double center_y = 0.13183;
	const double half = 0.0045;
	const int max_iterations = 700;

	Image albedo;
	for (int py = 0; py < S; ++py) {
		for (int px = 0; px < S; ++px) {
			const double cr = center_x - half + 2.0 * half * double(px) / double(S - 1);
			const double ci = center_y - half + 2.0 * half * double(py) / double(S - 1);

			double zr = 0.0;
			double zi = 0.0;
			double smooth_iterations = -1.0;
			for (int i = 0; i < max_iterations; ++i) {
				const double next_r = zr * zr - zi * zi + cr;
				zi = 2.0 * zr * zi + ci;
				zr = next_r;

				const double modulus = std::sqrt(zr * zr + zi * zi);
				if (modulus > 256.0) {
					
					smooth_iterations = double(i) + 1.0 - std::log(std::log(modulus)) / std::log(2.0);
					break;
				}
			}

			if (smooth_iterations < 0.0) { 
				albedo.set(px, py, Rgb{0.02f, 0.02f, 0.02f});
			} else {
				const float t = float(smooth_iterations) * 0.045f;
				albedo.set(px, py, Rgb{0.5f + 0.5f * std::cos(2.0f * pi * (t + 0.00f)),
				                       0.5f + 0.5f * std::cos(2.0f * pi * (t + 0.33f)),
				                       0.5f + 0.5f * std::cos(2.0f * pi * (t + 0.67f))});
			}
		}
	}

	saveRgb("fractal_albedo.png", albedo);
}

} 

int main(int argc, char** argv) {
	if (argc > 1) {
		output_directory = argv[1];
	}
	std::filesystem::create_directories(output_directory);

	struct Generator {
		const char* name;
		void (*run)();
	};
	const Generator generators[] = {
		{"bricks", bricks}, {"wood", wood},       {"marble", marble},   {"lava", lava},
		{"circuit", circuit}, {"uvgrid", uvgrid}, {"fractal", fractal},
	};

	for (const Generator& generator : generators) {
		generator.run();
		std::cout << "generated " << generator.name << '\n';
	}

	std::cout << "textures written to " << output_directory.string() << '\n';
	return 0;
}
