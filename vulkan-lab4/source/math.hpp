#pragma once
#include <cmath>

namespace math {
constexpr float pi = 3.14159265358979323846f;

constexpr float radians(float degrees) {
	return degrees * (pi / 180.0f);
}

struct Mat4 {
	float e[16] = {};
	float& at(int row, int column) { return e[column * 4 + row]; }
	float at(int row, int column) const { return e[column * 4 + row]; }

	static Mat4 identity() {
		Mat4 m;
		m.at(0, 0) = m.at(1, 1) = m.at(2, 2) = m.at(3, 3) = 1.0f;
		return m;
	}
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 r;
	for (int row = 0; row < 4; ++row) {
		for (int column = 0; column < 4; ++column) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.at(row, k) * b.at(k, column);
			}
			r.at(row, column) = sum;
		}
	}
	return r;
}

struct Vec3 {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, const Vec3& a) { return a * s; }

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3& a, const Vec3& b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }


inline Vec3 normalize(const Vec3& a) {
	const float l = length(a);
	return l > 1.0e-12f ? a * (1.0f / l) : Vec3{};
}

inline Vec3 directionFromAngles(float yaw, float pitch) {
	return {
		std::sin(yaw) * std::cos(pitch),
		-std::sin(pitch),
		std::cos(yaw) * std::cos(pitch),
	};
}

inline Mat4 translation(float x, float y, float z) {
	Mat4 m = Mat4::identity();
	m.at(0, 3) = x;
	m.at(1, 3) = y;
	m.at(2, 3) = z;
	return m;
}

inline Mat4 scaling(float x, float y, float z) {
	Mat4 m = Mat4::identity();
	m.at(0, 0) = x;
	m.at(1, 1) = y;
	m.at(2, 2) = z;
	return m;
}

inline Mat4 rotationX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 m = Mat4::identity();
	m.at(1, 1) = c;  m.at(1, 2) = -s;
	m.at(2, 1) = s;  m.at(2, 2) = c;
	return m;
}

inline Mat4 rotationY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 m = Mat4::identity();
	m.at(0, 0) = c;   m.at(0, 2) = s;
	m.at(2, 0) = -s;  m.at(2, 2) = c;
	return m;
}

inline Mat4 rotationZ(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 m = Mat4::identity();
	m.at(0, 0) = c;  m.at(0, 1) = -s;
	m.at(1, 0) = s;  m.at(1, 1) = c;
	return m;
}

inline Mat4 orthographic(float left, float right, float top, float bottom,
                         float near_plane, float far_plane) {
	Mat4 m;
	m.at(0, 0) = 2.0f / (right - left);
	m.at(0, 3) = -(right + left) / (right - left);
	m.at(1, 1) = 2.0f / (bottom - top);
	m.at(1, 3) = -(bottom + top) / (bottom - top);
	m.at(2, 2) = 1.0f / (far_plane - near_plane);
	m.at(2, 3) = -near_plane / (far_plane - near_plane);
	m.at(3, 3) = 1.0f;
	return m;
}

inline Mat4 perspective(float fov_y, float aspect, float near_plane, float far_plane) {
	const float t = std::tan(fov_y * 0.5f);
	Mat4 m;
	m.at(0, 0) = 1.0f / (aspect * t);
	m.at(1, 1) = 1.0f / t;
	m.at(2, 2) = far_plane / (far_plane - near_plane);
	m.at(2, 3) = -far_plane * near_plane / (far_plane - near_plane);
	m.at(3, 2) = 1.0f;
	return m;
}

inline Mat4 viewMatrix(const Vec3& position, const Vec3& right, const Vec3& down,
                       const Vec3& forward) {
	Mat4 m = Mat4::identity();

	const Vec3 axes[3] = {right, down, forward};
	for (int row = 0; row < 3; ++row) {
		m.at(row, 0) = axes[row].x;
		m.at(row, 1) = axes[row].y;
		m.at(row, 2) = axes[row].z;
		m.at(row, 3) = -dot(axes[row], position);
	}

	return m;
}


inline Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up) {
	const Vec3 forward = normalize(target - eye);
	Vec3 right = normalize(cross(up, forward));

	if (length(right) < 1.0e-6f) {
		const Vec3 fallback = std::abs(forward.z) < 0.99f
			                       ? Vec3{0.0f, 0.0f, 1.0f}
			                       : Vec3{1.0f, 0.0f, 0.0f};
		right = normalize(cross(fallback, forward));
	}

	const Vec3 down = normalize(cross(forward, right));
	return viewMatrix(eye, right, down, forward);
}


inline Mat4 rotationFromZ(const Vec3& direction) {
	const Vec3 z = normalize(direction);
	const Vec3 helper = std::abs(z.y) < 0.99f ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
	const Vec3 x = normalize(cross(helper, z));
	const Vec3 y = cross(z, x);

	Mat4 m = Mat4::identity();
	m.at(0, 0) = x.x;  m.at(1, 0) = x.y;  m.at(2, 0) = x.z;
	m.at(0, 1) = y.x;  m.at(1, 1) = y.y;  m.at(2, 1) = y.z;
	m.at(0, 2) = z.x;  m.at(1, 2) = z.y;  m.at(2, 2) = z.z;
	return m;
}

inline Mat4 normalMatrix(const Mat4& model) {
	const auto a = [&](int row, int column) { return model.at(row, column); };
	float cof[3][3];
	for (int r = 0; r < 3; ++r) {
		for (int c = 0; c < 3; ++c) {
			const int r0 = (r + 1) % 3, r1 = (r + 2) % 3;
			const int c0 = (c + 1) % 3, c1 = (c + 2) % 3;
			
			cof[r][c] = a(r0, c0) * a(r1, c1) - a(r0, c1) * a(r1, c0);
		}
	}

	const float det = a(0, 0) * cof[0][0] + a(0, 1) * cof[0][1] + a(0, 2) * cof[0][2];
	if (std::abs(det) < 1.0e-12f) {
		return Mat4::identity();
	}

	Mat4 m = Mat4::identity();
	for (int r = 0; r < 3; ++r) {
		for (int c = 0; c < 3; ++c) {
			m.at(r, c) = cof[r][c] / det;
		}
	}
	return m;
}

} 
