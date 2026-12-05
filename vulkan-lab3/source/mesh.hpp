#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "math.hpp"

namespace geometry {

using Float2 = std::array<float, 2>;
using Float3 = std::array<float, 3>;

struct Mesh {
	std::vector<Float3> positions;
	std::vector<Float3> normals;     
	std::vector<Float2> uvs;         
	std::vector<uint32_t> triangles; 
	std::vector<uint32_t> edges;     
};

namespace detail {

inline math::Vec3 toVec(const Float3& a) { return {a[0], a[1], a[2]}; }
inline Float3 toArray(const math::Vec3& v) { return {v.x, v.y, v.z}; }



inline math::Vec3 outwardNormal(const Mesh& mesh, uint32_t i, uint32_t j, uint32_t k) {
	const math::Vec3 p0 = toVec(mesh.positions[i]);
	const math::Vec3 p1 = toVec(mesh.positions[j]);
	const math::Vec3 p2 = toVec(mesh.positions[k]);
	return math::cross(p2 - p0, p1 - p0);
}



inline void addTriangleOutward(Mesh& mesh, uint32_t i, uint32_t j, uint32_t k,
                               const math::Vec3& outward) {
	if (math::dot(outwardNormal(mesh, i, j, k), outward) < 0.0f) {
		std::swap(j, k);
	}
	mesh.triangles.push_back(i);
	mesh.triangles.push_back(j);
	mesh.triangles.push_back(k);
}

} 


inline Mesh withFlatNormals(const Mesh& source) {
	Mesh result;
	std::vector<uint32_t> first_copy(source.positions.size(), UINT32_MAX);

	for (size_t t = 0; t + 2 < source.triangles.size(); t += 3) {
		const uint32_t index[3] = {
			source.triangles[t], source.triangles[t + 1], source.triangles[t + 2],
		};

		const Float3 normal = detail::toArray(
			math::normalize(detail::outwardNormal(source, index[0], index[1], index[2])));

		for (uint32_t original : index) {
			const uint32_t copy = uint32_t(result.positions.size());
			result.positions.push_back(source.positions[original]);
			result.normals.push_back(normal);
			if (!source.uvs.empty()) {
				result.uvs.push_back(source.uvs[original]);
			}
			result.triangles.push_back(copy);

			if (first_copy[original] == UINT32_MAX) {
				first_copy[original] = copy;
			}
		}
	}

	for (size_t e = 0; e + 1 < source.edges.size(); e += 2) {
		const uint32_t a = first_copy[source.edges[e]];
		const uint32_t b = first_copy[source.edges[e + 1]];
		if (a != UINT32_MAX && b != UINT32_MAX) {
			result.edges.push_back(a);
			result.edges.push_back(b);
		}
	}

	return result;
}


inline Mesh withSmoothNormals(const Mesh& source) {
	Mesh result = source;

	std::vector<math::Vec3> sum(source.positions.size());
	for (size_t t = 0; t + 2 < source.triangles.size(); t += 3) {
		const uint32_t i = source.triangles[t];
		const uint32_t j = source.triangles[t + 1];
		const uint32_t k = source.triangles[t + 2];

		const math::Vec3 n = detail::outwardNormal(source, i, j, k);
		sum[i] = sum[i] + n;
		sum[j] = sum[j] + n;
		sum[k] = sum[k] + n;
	}

	result.normals.clear();
	for (const math::Vec3& n : sum) {
		result.normals.push_back(detail::toArray(math::normalize(n)));
	}

	return result;
}


inline Mesh withSmoothNormalsByPosition(const Mesh& source) {
	Mesh result = source;

	const auto key = [](const Float3& p) {
		return std::array<long long, 3>{
			std::llround(double(p[0]) * 1.0e4),
			std::llround(double(p[1]) * 1.0e4),
			std::llround(double(p[2]) * 1.0e4),
		};
	};

	std::map<std::array<long long, 3>, math::Vec3> sum;
	for (size_t t = 0; t + 2 < source.triangles.size(); t += 3) {
		const uint32_t i = source.triangles[t];
		const uint32_t j = source.triangles[t + 1];
		const uint32_t k = source.triangles[t + 2];

		const math::Vec3 n = detail::outwardNormal(source, i, j, k);
		for (uint32_t index : {i, j, k}) {
			math::Vec3& accumulated = sum[key(source.positions[index])];
			accumulated = accumulated + n;
		}
	}

	result.normals.clear();
	for (const Float3& p : source.positions) {
		result.normals.push_back(detail::toArray(math::normalize(sum[key(p)])));
	}

	return result;
}

inline Mesh withOctahedralUVs(const Mesh& flat) {
	Mesh result = flat;
	result.uvs.assign(flat.positions.size(), Float2{0.0f, 0.0f});

	for (size_t t = 0; t + 2 < flat.triangles.size(); t += 3) {
		math::Vec3 centroid;
		for (size_t c = 0; c < 3; ++c) {
			centroid = centroid + detail::toVec(flat.positions[flat.triangles[t + c]]);
		}
		centroid = centroid * (1.0f / 3.0f);

		
		const float sign_x = centroid.x >= 0.0f ? 1.0f : -1.0f;
		const float sign_z = centroid.z >= 0.0f ? 1.0f : -1.0f;
		const bool lower_side = centroid.y > 0.0f;

		for (size_t c = 0; c < 3; ++c) {
			const uint32_t index = flat.triangles[t + c];
			math::Vec3 p = detail::toVec(flat.positions[index]);

			const float norm = std::abs(p.x) + std::abs(p.y) + std::abs(p.z);
			if (norm > 1.0e-6f) {
				p = p * (1.0f / norm);
			}

			float a = p.x;
			float b = p.z;
			if (lower_side) {
				a = (1.0f - std::abs(p.z)) * sign_x;
				b = (1.0f - std::abs(p.x)) * sign_z;
			}

			result.uvs[index] = {0.5f + 0.5f * a, 0.5f + 0.5f * b};
		}
	}

	return result;
}

inline Mesh withBoxUVs(const Mesh& flat) {
	Mesh result = flat;
	result.uvs.assign(flat.positions.size(), Float2{0.0f, 0.0f});

	for (size_t i = 0; i < flat.positions.size(); ++i) {
		const Float3& p = flat.positions[i];
		const Float3& n = flat.normals[i];

		float u = 0.0f;
		float v = 0.0f;
		if (std::abs(n[0]) > 0.5f) {         
			u = 0.5f + (n[0] > 0.0f ? 1.0f : -1.0f) * p[2];
			v = 0.5f + p[1];
		} else if (std::abs(n[2]) > 0.5f) {  
			u = 0.5f - (n[2] > 0.0f ? 1.0f : -1.0f) * p[0];
			v = 0.5f + p[1];
		} else {                             
			u = 0.5f + p[0];
			v = n[1] < 0.0f ? 0.5f - p[2] : 0.5f + p[2];
		}

		result.uvs[i] = {u, v};
	}

	return result;
}

inline Mesh makeBox() {
	Mesh mesh;

	
	for (int corner = 0; corner < 8; ++corner) {
		mesh.positions.push_back({
			(corner & 1) ? 0.5f : -0.5f,
			(corner & 2) ? 0.5f : -0.5f,
			(corner & 4) ? 0.5f : -0.5f,
		});
	}

	for (int axis = 0; axis < 3; ++axis) {
		for (int side = 0; side < 2; ++side) {
			const int b = (axis + 1) % 3;
			const int c = (axis + 2) % 3;

			
			const auto corner = [&](int side_b, int side_c) {
				return uint32_t((side << axis) | (side_b << b) | (side_c << c));
			};

			
			const uint32_t q[4] = {corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)};

			Float3 outward = {0.0f, 0.0f, 0.0f};
			outward[size_t(axis)] = side ? 1.0f : -1.0f;

			detail::addTriangleOutward(mesh, q[0], q[1], q[2], detail::toVec(outward));
			detail::addTriangleOutward(mesh, q[0], q[2], q[3], detail::toVec(outward));
		}
	}

	return mesh;
}


inline Mesh makeSphere(int rings = 8, int segments = 16) {
	Mesh mesh;

	mesh.positions.push_back({0.0f, 1.0f, 0.0f}); 

	for (int r = 1; r < rings; ++r) {
		const float theta = math::pi * float(r) / float(rings);
		for (int s = 0; s < segments; ++s) {
			const float phi = 2.0f * math::pi * float(s) / float(segments);
			mesh.positions.push_back({
				std::sin(theta) * std::cos(phi),
				std::cos(theta),
				std::sin(theta) * std::sin(phi),
			});
		}
	}

	mesh.positions.push_back({0.0f, -1.0f, 0.0f}); 
	const uint32_t bottom = uint32_t(mesh.positions.size() - 1);

	const auto ring_vertex = [&](int ring, int s) {
		return uint32_t(1 + (ring - 1) * segments + (s % segments));
	};

	const auto add = [&](uint32_t i, uint32_t j, uint32_t k) {
		
		const math::Vec3 centroid = detail::toVec(mesh.positions[i]) +
		                            detail::toVec(mesh.positions[j]) +
		                            detail::toVec(mesh.positions[k]);
		detail::addTriangleOutward(mesh, i, j, k, centroid);
	};

	for (int s = 0; s < segments; ++s) {
		add(0, ring_vertex(1, s), ring_vertex(1, s + 1));
	}

	for (int r = 1; r + 1 < rings; ++r) {
		for (int s = 0; s < segments; ++s) {
			const uint32_t a = ring_vertex(r, s);
			const uint32_t b = ring_vertex(r, s + 1);
			const uint32_t c = ring_vertex(r + 1, s + 1);
			const uint32_t d = ring_vertex(r + 1, s);
			add(a, b, c);
			add(a, c, d);
		}
	}

	for (int s = 0; s < segments; ++s) {
		add(bottom, ring_vertex(rings - 1, s + 1), ring_vertex(rings - 1, s));
	}

	mesh.normals.clear();
	mesh.uvs.clear();
	for (const Float3& p : mesh.positions) {
		mesh.normals.push_back(detail::toArray(math::normalize(detail::toVec(p))));

		
		
		const float longitude = std::atan2(p[2], p[0]) / (2.0f * math::pi);
		mesh.uvs.push_back({longitude + 0.5f, 0.5f - std::asin(std::clamp(p[1], -1.0f, 1.0f)) / math::pi});
	}

	return mesh;
}

inline Mesh makeConeLines(int segments = 32, int generatrices = 8) {
	Mesh mesh;

	mesh.positions.push_back({0.0f, 0.0f, 0.0f}); 

	for (int s = 0; s < segments; ++s) {
		const float phi = 2.0f * math::pi * float(s) / float(segments);
		mesh.positions.push_back({std::cos(phi), std::sin(phi), 1.0f});
	}

	mesh.positions.push_back({0.0f, 0.0f, 1.0f}); 
	const uint32_t centre = uint32_t(mesh.positions.size() - 1);

	
	for (int s = 0; s < segments; ++s) {
		mesh.edges.push_back(uint32_t(1 + s));
		mesh.edges.push_back(uint32_t(1 + (s + 1) % segments));
	}

	
	for (int g = 0; g < generatrices; ++g) {
		mesh.edges.push_back(0);
		mesh.edges.push_back(uint32_t(1 + g * segments / generatrices));
	}

	
	mesh.edges.push_back(0);
	mesh.edges.push_back(centre);

	mesh.normals.assign(mesh.positions.size(), Float3{0.0f, 0.0f, 0.0f});
	mesh.uvs.assign(mesh.positions.size(), Float2{0.0f, 0.0f});

	return mesh;
}

} 
