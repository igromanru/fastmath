#pragma once

// fastmath.hpp - header only, CRT free scalar math.
// Author: DeepSeek 4.1 Flash
//
// Everything below is implemented with SSE intrinsics, bit manipulation and
// minimax/Taylor polynomials. There is no call into the C runtime, no heap
// allocation and no mutable static state, so the header is safe to use from a
// NoCRT image.
//
// The overloads are type generic the same way <cmath> is: float, double and
// long double keep their type, integral arguments are promoted to double. All
// kernels run in double precision, float overloads round once at the end.
//
// Accuracy: the single precision overloads are within one ulp of the correctly
// rounded result, the double precision ones within a few ulp. Argument
// reduction for the trigonometric functions is exact for |x| < 5.4e10 and stays
// within a few ulp up to 7.8e15; beyond that the argument is first folded into
// (-2pi, 2pi) with fmod, which keeps the result bounded and continuous but
// loses relative accuracy as the magnitude grows.
//
// Everything here is constexpr. sqrt is the one kernel that cannot be written
// with an intrinsic for constant evaluation, so it falls back to a software
// version that returns the same bits; see d_sqrt_cx. Constant evaluation always
// rounds to nearest, whatever the runtime floating point mode is, and MSVC caps
// the work per translation unit (/constexpr:steps), so a large constexpr table
// may need that limit raised.

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#	include <xmmintrin.h>
#	include <emmintrin.h>
#	define FASTMATH_SSE2 1
#elif defined(_M_IX86) || defined(__i386__)
#	if defined(_M_IX86_FP) && _M_IX86_FP >= 2
#		include <xmmintrin.h>
#		include <emmintrin.h>
#		define FASTMATH_SSE2 1
#	else
#		error "FastMath.hpp requires SSE2"
#	endif
#else
#	error "FastMath.hpp requires an x86/x64 target"
#endif

namespace fastmath
{
	// ---------------------------------------------------------------------
	// Constants, as variable templates so the precision follows the type:
	// fastmath::pi<float>, fastmath::pi<double>, fastmath::pi<long double>.
	// ---------------------------------------------------------------------
	template <typename T> inline constexpr T pi            = static_cast<T>(3.14159265358979323846264338327950288);
	template <typename T> inline constexpr T two_pi        = static_cast<T>(6.28318530717958647692528676655900577);
	template <typename T> inline constexpr T tau           = static_cast<T>(6.28318530717958647692528676655900577);
	template <typename T> inline constexpr T half_pi       = static_cast<T>(1.57079632679489661923132169163975144);
	template <typename T> inline constexpr T quarter_pi    = static_cast<T>(0.78539816339744830961566084581987572);
	template <typename T> inline constexpr T inv_pi        = static_cast<T>(0.31830988618379067153776752674502872);
	template <typename T> inline constexpr T two_over_pi   = static_cast<T>(0.63661977236758134307553505349005745);
	template <typename T> inline constexpr T e             = static_cast<T>(2.71828182845904523536028747135266250);
	template <typename T> inline constexpr T ln2           = static_cast<T>(0.69314718055994530941723212145817657);
	template <typename T> inline constexpr T ln10          = static_cast<T>(2.30258509299404568401799145468436421);
	template <typename T> inline constexpr T log2_e        = static_cast<T>(1.44269504088896340735992468100189214);
	template <typename T> inline constexpr T log10_e       = static_cast<T>(0.43429448190325182765112891891660508);
	template <typename T> inline constexpr T sqrt2         = static_cast<T>(1.41421356237309504880168872420969808);
	template <typename T> inline constexpr T sqrt3         = static_cast<T>(1.7320508075688772);
	template <typename T> inline constexpr T inv_sqrt3     = static_cast<T>(0.57735026918962584);
	template <typename T> inline constexpr T sqrt3_half    = static_cast<T>(0.8660254037844386);
	template <typename T> inline constexpr T deg_to_rad    = static_cast<T>(0.01745329251994329576923690768488613);
	template <typename T> inline constexpr T rad_to_deg    = static_cast<T>(57.2957795130823208767981548141051703);
	template <typename T> inline constexpr T epsilon       = std::numeric_limits<T>::epsilon();
	template <typename T> inline constexpr T infinity      = std::numeric_limits<T>::infinity();
	template <typename T> inline constexpr T nan           = std::numeric_limits<T>::quiet_NaN();

	namespace detail
	{
		// -----------------------------------------------------------------
		// Double precision constants used by the kernels.
		// -----------------------------------------------------------------
		inline constexpr double k_pi           = 3.14159265358979323846;
		inline constexpr double k_two_pi       = 6.28318530717958647693;
		inline constexpr double k_half_pi      = 1.57079632679489661923;
		inline constexpr double k_quarter_pi   = 0.78539816339744830962;
		inline constexpr double k_three_quart  = 2.35619449019234492885;
		inline constexpr double k_pi_lo        = 1.22464679914735320717e-16;
		inline constexpr double k_half_pi_lo   = 6.12323399573676603587e-17;
		inline constexpr double k_quarter_lo   = 3.06161699786838301793e-17;
		inline constexpr double k_two_over_pi  = 0.63661977236758134308;
		inline constexpr double k_ln2          = 0.69314718055994530942;
		inline constexpr double k_ln2_hi       = 6.93147180369123816490e-01;
		inline constexpr double k_ln2_lo       = 1.90821492927058770002e-10;
		inline constexpr double k_log2_e       = 1.44269504088896340736;
		inline constexpr double k_inv_ln2      = 1.44269504088896340736;
		inline constexpr double k_inv_ln10     = 0.43429448190325182765;
		inline constexpr double k_log10_2      = 0.30102999566398119521;
		inline constexpr double k_ln10_hi      = 2.30258509299404568402;
		inline constexpr double k_sqrt_half    = 0.70710678118654752440;
		inline constexpr double k_tan_pi_8     = 0.41421356237309504880;
		inline constexpr double k_tan_3pi_8    = 2.41421356237309504880;
		inline constexpr double k_ln2_half     = 0.34657359027997265471;
		inline constexpr double k_deg_to_rad   = 0.0174532925199432957692;
		inline constexpr double k_rad_to_deg   = 57.2957795130823208768;
		inline constexpr double k_inf          = std::numeric_limits<double>::infinity();
		inline constexpr double k_nan          = std::numeric_limits<double>::quiet_NaN();

		// pi/2 split into eight 18 bit chunks. For |k| < 2^35 the product
		// k*chunk is representable without rounding, so k*(pi/2) can be
		// subtracted from x exactly (Cody-Waite reduction).
		inline constexpr double k_c1 = 1.5707931518554688;
		inline constexpr double k_c2 = 3.1749368645250797e-06;
		inline constexpr double k_c3 = 2.5633384304057927e-12;
		inline constexpr double k_c4 = 5.7210722839923581e-18;
		inline constexpr double k_c5 = 1.1644182708817757e-22;
		inline constexpr double k_c6 = 2.9038401329492987e-28;
		inline constexpr double k_c7 = 1.5840961871681146e-33;
		inline constexpr double k_c8 = 6.8189649559342810e-39;

		// Kernels are implemented in dependency order further down, these keep
		// the ordering free.
		inline constexpr double d_exp(double x) noexcept;
		inline constexpr double d_exp2(double x) noexcept;
		inline constexpr double d_expm1(double x) noexcept;
		inline constexpr double d_log(double x) noexcept;
		inline constexpr double d_log2(double x) noexcept;
		inline constexpr double d_log10(double x) noexcept;
		inline constexpr double d_log1p(double x) noexcept;
		inline constexpr double d_pow(double x, double y) noexcept;

		inline constexpr uint64_t k_sign_mask = 0x8000000000000000ull;
		inline constexpr uint64_t k_exp_mask  = 0x7ff0000000000000ull;
		inline constexpr uint64_t k_mant_mask = 0x000fffffffffffffull;
		inline constexpr uint64_t k_abs_mask  = 0x7fffffffffffffffull;

		// -----------------------------------------------------------------
		// Bit level primitives.
		// -----------------------------------------------------------------
		inline constexpr uint64_t d_bits(double x) noexcept
		{
			return std::bit_cast<uint64_t>(x);
		}

		inline constexpr double d_from_bits(uint64_t b) noexcept
		{
			return std::bit_cast<double>(b);
		}

		inline constexpr double d_abs(double x) noexcept
		{
			return d_from_bits(d_bits(x) & k_abs_mask);
		}

		inline constexpr double d_signbit(double x) noexcept
		{
			return (d_bits(x) & k_sign_mask) != 0;
		}

		inline constexpr double d_copysign(double x, double y) noexcept
		{
			return d_from_bits((d_bits(x) & k_abs_mask) | (d_bits(y) & k_sign_mask));
		}

		inline constexpr bool d_isnan(double x) noexcept
		{
			return x != x;
		}

		inline constexpr bool d_isinf(double x) noexcept
		{
			return (d_bits(x) & k_abs_mask) == k_exp_mask;
		}

		inline constexpr bool d_isfinite(double x) noexcept
		{
			return (d_bits(x) & k_exp_mask) != k_exp_mask;
		}

		// 2^n for -1022 <= n <= 1023, exact.
		inline constexpr double d_pow2(int n) noexcept
		{
			return d_from_bits(static_cast<uint64_t>(n + 1023) << 52);
		}

		inline constexpr double d_ldexp(double x, int n) noexcept
		{
			if (x == 0.0 || n == 0 || !d_isfinite(x))
				return x;

			// Apply the exponent in chunks the exponent field can hold, the
			// remaining part is a single multiply.
			while (n > 1023)
			{
				x *= d_pow2(1023);
				n -= 1023;
			}
			while (n < -1022)
			{
				x *= d_pow2(-1022);
				n += 1022;
			}
			return x * d_pow2(n);
		}

		inline constexpr double d_frexp(double x, int* exponent) noexcept
		{
			uint64_t bits = d_bits(x);
			int e = static_cast<int>((bits >> 52) & 0x7ff);

			if (e == 0x7ff)
			{
				if (exponent) *exponent = 0;
				return x;
			}

			if (e == 0)
			{
				if (x == 0.0)
				{
					if (exponent) *exponent = 0;
					return x;
				}
				// Subnormal: scale into the normal range, 2^54 always suffices.
				x *= d_pow2(54);
				bits = d_bits(x);
				e = static_cast<int>((bits >> 52) & 0x7ff) - 54;
			}

			if (exponent) *exponent = e - 1022;
			return d_from_bits((bits & k_sign_mask) | (0x3feull << 52) | (bits & k_mant_mask));
		}

		// -----------------------------------------------------------------
		// Square root.
		// -----------------------------------------------------------------
		// Software square root for constant evaluation, the SSE intrinsic is
		// not usable there. Defined below, once two_prod is available.
		inline constexpr double d_sqrt_cx(double x) noexcept;

		inline constexpr double d_sqrt(double x) noexcept
		{
			if (std::is_constant_evaluated())
				return d_sqrt_cx(x);
			const __m128d v = _mm_set_sd(x);
			return _mm_cvtsd_f64(_mm_sqrt_sd(v, v));
		}

		inline constexpr float f_sqrt(float x) noexcept
		{
			if (std::is_constant_evaluated())
				return static_cast<float>(d_sqrt_cx(static_cast<double>(x)));
			const __m128 v = _mm_set_ss(x);
			return _mm_cvtss_f32(_mm_sqrt_ss(v));
		}

		inline constexpr double d_rsqrt(double x) noexcept
		{
			return 1.0 / d_sqrt(x);
		}

		// -----------------------------------------------------------------
		// Floating point to integer rounding.
		// -----------------------------------------------------------------
		inline constexpr double d_trunc(double x) noexcept
		{
			// |x| >= 2^63 means the value is already integral (or inf/NaN).
			if (!(d_abs(x) < 9223372036854775808.0))
				return x;
			return static_cast<double>(static_cast<int64_t>(x));
		}

		inline constexpr double d_floor(double x) noexcept
		{
			const double t = d_trunc(x);
			return (t > x) ? t - 1.0 : t;
		}

		inline constexpr double d_ceil(double x) noexcept
		{
			const double t = d_trunc(x);
			return (t < x) ? t + 1.0 : t;
		}

		inline constexpr double d_round(double x) noexcept
		{
			// Half away from zero, without the 0.49999999999999994 pitfall of
			// floor(x + 0.5).
			const double t = d_trunc(x);
			const double f = x - t;
			if (f >= 0.5) return t + 1.0;
			if (f <= -0.5) return t - 1.0;
			return t;
		}

		// Round half to even, honours the current rounding mode.
		inline constexpr double d_rint(double x) noexcept
		{
			// 1.5*2^52 keeps x+magic inside [2^52, 2^53) for |x| < 2^51, the
			// only binade of doubles whose spacing is exactly 1. With a plain
			// 2^52 magic negative arguments end up in [2^51, 2^52) and would be
			// rounded to multiples of 0.5.
			constexpr double magic = 6755399441055744.0;
			if (!(d_abs(x) < 4503599627370496.0))
				return x;
			const double t = (x + magic) - magic;
			return (t == 0.0) ? d_copysign(0.0, x) : t;
		}

		inline constexpr double d_fract(double x) noexcept
		{
			return x - d_floor(x);
		}

		// -----------------------------------------------------------------
		// Error free transformations.
		// -----------------------------------------------------------------
		inline constexpr void d_two_prod(double a, double b, double& product, double& error) noexcept
		{
			// Beyond this magnitude a*2^27 would overflow and the result would
			// be inf/0 anyway, so the error term is not needed.
			if (!(d_abs(a) < 1.0e290) || !(d_abs(b) < 1.0e290))
			{
				product = a * b;
				error = 0.0;
				return;
			}
			constexpr double splitter = 134217729.0; // 2^27 + 1
			const double t = a * splitter;
			const double ah = t - (t - a);
			const double al = a - ah;
			const double u = b * splitter;
			const double bh = u - (u - b);
			const double bl = b - bh;
			product = a * b;
			error = ((ah * bh - product) + ah * bl + al * bh) + al * bl;
		}

		// Knuth two-sum, exact for any a, b whose sum does not overflow.
		inline constexpr void d_two_sum(double a, double b, double& sum, double& error) noexcept
		{
			const double s = a + b;
			const double bb = s - a;
			error = (a - (s - bb)) + (b - bb);
			sum = s;
		}

		// Constant evaluation only (see d_sqrt). Newton from the exponent
		// halving estimate, then the correctly rounded neighbour is picked with
		// an exact comparison against the rounding midpoint, so the last bit
		// matches the SSE square root.
		inline constexpr double d_sqrt_cx(double x) noexcept
		{
			if (d_isnan(x) || d_isinf(x) || x == 0.0)
				return x;
			if (x < 0.0)
				return k_nan;

			// x = xs * 2^(2k) with xs in [0.5, 2), so the loop below can
			// neither overflow nor go subnormal and the result is only rescaled
			// by an exact power of two.
			int e = 0;
			const double m = d_frexp(x, &e);
			const double xs = m * ((e & 1) ? 2.0 : 1.0);
			const int k = e >> 1;

			double y = d_from_bits(0x1ff8000000000000ull + (d_bits(xs) >> 1));
			for (int i = 0; i < 6; ++i)
				y = 0.5 * (y + xs / y);

			// Newton leaves y within an ulp. The midpoint to a neighbour is
			// y +- ulp/2, so its square is y^2 +- y*ulp + ulp^2/4; a square
			// root can never sit exactly on one, so the sign decides.
			const double up = d_from_bits(d_bits(y) + 1);
			const double dn = d_from_bits(d_bits(y) - 1);
			const double uu = up - y;
			const double ud = y - dn;

			double p, err, hi, lo;
			d_two_prod(y, y, p, err);

			d_two_sum(p, y * uu, hi, lo);
			lo += err + uu * uu * 0.25;
			if ((xs > hi) || (xs == hi && lo < 0.0))
				return d_ldexp(up, k);

			d_two_sum(p, -(y * ud), hi, lo);
			lo += err + ud * ud * 0.25;
			if ((xs < hi) || (xs == hi && lo > 0.0))
				return d_ldexp(dn, k);

			return d_ldexp(y, k);
		}

		// -----------------------------------------------------------------
		// Remainder. Exact: the divisor is scaled with powers of two only and
		// every subtraction cancels exactly (the operands stay within a factor
		// of two), so the result is the true floating point remainder.
		// -----------------------------------------------------------------
		inline constexpr double d_fmod(double x, double y) noexcept
		{
			if (d_isnan(x) || d_isnan(y) || d_isinf(x) || y == 0.0)
				return k_nan;
			if (d_isinf(y))
				return x;

			double ax = d_abs(x);
			const double ay = d_abs(y);
			if (ax < ay)
				return x;
			if (ax == ay)
				return d_copysign(0.0, x);

			// Largest power of two multiple of |y| that still fits in |x|. The
			// comparison with ax also stops the doubling before it overflows.
			double t = ay;
			for (;;)
			{
				const double next = t * 2.0;
				if (!(next <= ax))
					break;
				t = next;
			}

			// Invariant: t <= ax < 2t, so every subtraction below is exact.
			while (t >= ay)
			{
				if (ax >= t)
					ax -= t;
				t *= 0.5;
			}

			return d_copysign(ax, x);
		}

		inline constexpr double d_mod(double x, double y) noexcept
		{
			if (d_isnan(x) || d_isnan(y) || d_isinf(x) || y == 0.0)
				return k_nan;
			if (d_isinf(y))
				return x;
			return x - y * d_floor(x / y);
		}

		// -----------------------------------------------------------------
		// Trigonometric argument reduction.
		//
		// Returns r in [-pi/4, pi/4] and the quadrant q with x = q*(pi/2) + r,
		// q taken modulo 4.
		//   |x| < 5.4e10      chunked subtraction, exact
		//   |x| < 7.8e15      error free products, exact
		//   larger            folded into (-2pi, 2pi) first with fmod
		// -----------------------------------------------------------------

		// r -= k*c, keeping both the rounding error of the product and the
		// error of the subtraction itself in the (eh, el) accumulator.
		inline constexpr void d_reduce_step(double& r, double& eh, double& el, double k, double c) noexcept
		{
			double p, e, t, u, v, s;
			d_two_prod(k, c, p, e);
			d_two_sum(r, -p, s, t);
			r = s;
			d_two_sum(eh, t, u, v);
			eh = u;
			el += v;
			d_two_sum(eh, -e, u, v);
			eh = u;
			el += v;
		}

		inline constexpr double d_reduce_halfpi(double x, int& quadrant) noexcept
		{
			if (!(d_abs(x) < k_inf))
			{
				quadrant = 0;
				return k_nan;
			}

			// 2^53*(pi/2): above this the integer k itself stops being exact.
			if (!(d_abs(x) < 7.85398163397448279e15))
				x = d_fmod(x, k_two_pi);

			const double k = d_rint(x * k_two_over_pi);
			double r;
			if (d_abs(k) < 34359738368.0) // 2^35
			{
				// Every k*chunk product is exact in this range, and so is every
				// subtraction: the running remainder and the next product always
				// have the same magnitude.
				r = x - k * k_c1;
				r -= k * k_c2;
				r -= k * k_c3;
				r -= k * k_c4;
				r -= k * k_c5;
				r -= k * k_c6;
				r -= k * k_c7;
				r -= k * k_c8;
			}
			else
			{
				// The products are no longer exact here. Their errors are the
				// same size as the reduced argument when x sits close to a
				// multiple of pi/2, so a single accumulator would swallow the
				// answer; (eh, el) holds the two words that are needed.
				double eh = 0.0;
				double el = 0.0;
				r = x;
				d_reduce_step(r, eh, el, k, k_c1);
				d_reduce_step(r, eh, el, k, k_c2);
				d_reduce_step(r, eh, el, k, k_c3);
				d_reduce_step(r, eh, el, k, k_c4);
				d_reduce_step(r, eh, el, k, k_c5);
				d_reduce_step(r, eh, el, k, k_c6);
				d_reduce_step(r, eh, el, k, k_c7);
				d_reduce_step(r, eh, el, k, k_c8);
				// r and eh cancel almost completely, so this add is exact.
				r = (r + eh) + el;
			}

			int64_t kq = static_cast<int64_t>(k);
			if (d_abs(r) > k_quarter_pi)
			{
				// x*(2/pi) sat right on a half integer and rounded to the wrong
				// side: step back by half a period.
				if (r > 0.0)
				{
					r -= k_c1;
					r -= k_c2;
					r -= k_c3;
					r -= k_c4;
					r -= k_c5;
					r -= k_c6;
					r -= k_c7;
					r -= k_c8;
					++kq;
				}
				else
				{
					r += k_c1;
					r += k_c2;
					r += k_c3;
					r += k_c4;
					r += k_c5;
					r += k_c6;
					r += k_c7;
					r += k_c8;
					--kq;
				}
			}

			quadrant = static_cast<int>(static_cast<uint64_t>(kq) & 3ull);
			return r;
		}

		// sin(r)/r and cos(r) for |r| <= pi/4, in z = r*r.
		inline constexpr double d_sin_poly(double z) noexcept
		{
			double p = 1.0 / 355687428096000.0;  // 1/17!
			p = p * z - 1.0 / 1307674368000.0;   // 1/15!
			p = p * z + 1.0 / 6227020800.0;      // 1/13!
			p = p * z - 1.0 / 39916800.0;        // 1/11!
			p = p * z + 1.0 / 362880.0;          // 1/9!
			p = p * z - 1.0 / 5040.0;            // 1/7!
			p = p * z + 1.0 / 120.0;             // 1/5!
			p = p * z - 1.0 / 6.0;               // 1/3!
			p = p * z + 1.0;
			return p;
		}

		inline constexpr double d_cos_poly(double z) noexcept
		{
			double p = 1.0 / 20922789888000.0;   // 1/16!
			p = p * z - 1.0 / 87178291200.0;     // 1/14!
			p = p * z + 1.0 / 479001600.0;       // 1/12!
			p = p * z - 1.0 / 3628800.0;         // 1/10!
			p = p * z + 1.0 / 40320.0;           // 1/8!
			p = p * z - 1.0 / 720.0;             // 1/6!
			p = p * z + 1.0 / 24.0;              // 1/4!
			p = p * z - 1.0 / 2.0;               // 1/2!
			p = p * z + 1.0;
			return p;
		}

		inline constexpr double d_sin(double x) noexcept
		{
			int q = 0;
			const double r = d_reduce_halfpi(x, q);
			const double z = r * r;
			const double v = (q & 1) ? d_cos_poly(z) : r * d_sin_poly(z);
			return (q & 2) ? -v : v;
		}

		inline constexpr double d_cos(double x) noexcept
		{
			int q = 0;
			const double r = d_reduce_halfpi(x, q);
			const double v = (q & 1) ? r * d_sin_poly(r * r) : d_cos_poly(r * r);
			return (q == 1 || q == 2) ? -v : v;
		}

		inline constexpr void d_sincos(double x, double& s, double& c) noexcept
		{
			int q = 0;
			const double r = d_reduce_halfpi(x, q);
			const double z = r * r;
			const double sr = r * d_sin_poly(z);
			const double cr = d_cos_poly(z);
			switch (q)
			{
			case 0: s = sr; c = cr; break;
			case 1: s = cr; c = -sr; break;
			case 2: s = -sr; c = -cr; break;
			default: s = -cr; c = sr; break;
			}
		}

		inline constexpr double d_tan(double x) noexcept
		{
			double s, c;
			d_sincos(x, s, c);
			return s / c;
		}

		// -----------------------------------------------------------------
		// Inverse trigonometric functions.
		// -----------------------------------------------------------------

		// (atan(s) - s) / s^3 for |s| <= sqrt(2)-1, minimax fit (deg 11 in z,
		// max error 1.2e-18 on that interval).
		inline constexpr double d_atan_poly(double s) noexcept
		{
			const double z = s * s;
			double p = 0.016285756855221028;
			p = p * z - 0.034570561981427744;
			p = p * z + 0.045515932206265493;
			p = p * z - 0.052304542706502442;
			p = p * z + 0.058789289978347752;
			p = p * z - 0.066664248857382549;
			p = p * z + 0.076922963750321427;
			p = p * z - 0.090909087535008773;
			p = p * z + 0.11111111105155447;
			p = p * z - 0.14285714285659828;
			p = p * z + 0.19999999999999804;
			p = p * z - 0.33333333333333331;
			return s + s * z * p;
		}

		inline constexpr double d_atan(double x) noexcept
		{
			if (d_isnan(x))
				return x;

			const bool negative = d_signbit(x) != 0;
			const double ax = d_abs(x);
			double r;
			if (ax <= k_tan_pi_8)
			{
				r = d_atan_poly(ax);
			}
			else if (ax <= k_tan_3pi_8)
			{
				// atan(x) = pi/4 + atan((x-1)/(x+1)), argument in [-tan(pi/8), tan(pi/8)]
				r = (k_quarter_pi + d_atan_poly((ax - 1.0) / (ax + 1.0))) + k_quarter_lo;
			}
			else
			{
				// atan(x) = pi/2 - atan(1/x)
				r = (k_half_pi - d_atan_poly(1.0 / ax)) + k_half_pi_lo;
			}
			return negative ? -r : r;
		}

		inline constexpr double d_atan2(double y, double x) noexcept
		{
			if (d_isnan(x) || d_isnan(y))
				return k_nan;

			const bool ny = d_signbit(y) != 0;
			const bool nx = d_signbit(x) != 0;

			if (d_isinf(x))
			{
				if (d_isinf(y))
				{
					const double r = nx ? k_three_quart : k_quarter_pi;
					return ny ? -r : r;
				}
				const double r = nx ? k_pi : 0.0;
				return ny ? -r : r;
			}

			if (y == 0.0)
			{
				// sign of the zero result follows y, atan2(+-0, -x) is +-pi
				if (nx)
					return ny ? -k_pi : k_pi;
				return y;
			}

			if (d_isinf(y))
				return ny ? -k_half_pi : k_half_pi;

			if (x == 0.0)
				return ny ? -k_half_pi : k_half_pi;

			const double ay = d_abs(y);
			const double ax = d_abs(x);
			double r;
			if (ay > ax)
				r = (k_half_pi - d_atan(ax / ay)) + k_half_pi_lo;
			else if (ay < ax)
				r = d_atan(ay / ax);
			else
				r = k_quarter_pi + k_quarter_lo;

			if (nx)
				r = (k_pi - r) + k_pi_lo;

			return ny ? -r : r;
		}

		inline constexpr double d_asin(double x) noexcept
		{
			if (d_isnan(x))
				return x;
			const double ax = d_abs(x);
			if (ax > 1.0)
				return k_nan;
			if (ax == 1.0)
				return d_signbit(x) ? -k_half_pi : k_half_pi;
			// (1-x)*(1+x) keeps the precision near +-1
			return d_atan2(x, d_sqrt((1.0 - x) * (1.0 + x)));
		}

		inline constexpr double d_acos(double x) noexcept
		{
			if (d_isnan(x))
				return x;
			if (d_abs(x) > 1.0)
				return k_nan;
			return d_atan2(d_sqrt((1.0 - x) * (1.0 + x)), x);
		}

		// -----------------------------------------------------------------
		// Hyperbolic functions.
		// -----------------------------------------------------------------
		inline constexpr double d_sinh(double x) noexcept
		{
			// expm1 keeps the small argument precision
			return 0.5 * (d_expm1(x) - d_expm1(-x));
		}

		inline constexpr double d_cosh(double x) noexcept
		{
			const double e = d_exp(d_abs(x));
			return 0.5 * (e + 1.0 / e);
		}

		inline constexpr double d_tanh(double x) noexcept
		{
			if (d_abs(x) > 20.0)
				return d_signbit(x) ? -1.0 : 1.0;
			const double t = d_expm1(2.0 * x);
			return t / (t + 2.0);
		}

		inline constexpr double d_asinh(double x) noexcept
		{
			const double ax = d_abs(x);
			double r;
			if (ax > 1.0e154)
			{
				// log(x + sqrt(x^2+1)) is log(2x) for large arguments
				r = d_log(ax) + k_ln2;
			}
			else if (ax < 0.5)
			{
				// log1p form, no cancellation for small arguments
				r = d_log1p(ax + ax * ax / (1.0 + d_sqrt(1.0 + ax * ax)));
			}
			else
			{
				r = d_log(ax + d_sqrt(1.0 + ax * ax));
			}
			return d_signbit(x) ? -r : r;
		}

		inline constexpr double d_acosh(double x) noexcept
		{
			if (x < 1.0)
				return k_nan;
			// log1p keeps the precision near 1, where the result is close to 0
			return d_log1p((x - 1.0) + d_sqrt((x - 1.0) * (x + 1.0)));
		}

		inline constexpr double d_atanh(double x) noexcept
		{
			const double ax = d_abs(x);
			if (ax > 1.0)
				return k_nan;
			if (ax == 1.0)
				return d_signbit(x) ? -k_inf : k_inf;
			const double r = 0.5 * d_log1p(2.0 * ax / (1.0 - ax));
			return d_signbit(x) ? -r : r;
		}

		// -----------------------------------------------------------------
		// exp(r) for |r| <= ln2/2, exact rational Taylor coefficients.
		// -----------------------------------------------------------------
		inline constexpr double d_exp_poly(double r) noexcept
		{
			double p = 1.0 / 87178291200.0;      // 1/14!
			p = p * r + 1.0 / 6227020800.0;      // 1/13!
			p = p * r + 1.0 / 479001600.0;       // 1/12!
			p = p * r + 1.0 / 39916800.0;        // 1/11!
			p = p * r + 1.0 / 3628800.0;         // 1/10!
			p = p * r + 1.0 / 362880.0;          // 1/9!
			p = p * r + 1.0 / 40320.0;           // 1/8!
			p = p * r + 1.0 / 5040.0;            // 1/7!
			p = p * r + 1.0 / 720.0;             // 1/6!
			p = p * r + 1.0 / 120.0;             // 1/5!
			p = p * r + 1.0 / 24.0;              // 1/4!
			p = p * r + 1.0 / 6.0;               // 1/3!
			p = p * r + 0.5;                     // 1/2!
			p = p * r + 1.0;
			p = p * r + 1.0;
			return p;
		}

		inline constexpr double d_exp(double x) noexcept
		{
			if (d_isnan(x))
				return x;
			if (x > 7.09782712893383973096e+02)
				return k_inf;
			if (x < -7.45133219101941108420e+02)
				return 0.0;

			const double n = d_rint(x * k_log2_e);
			// n*ln2_hi is exact and x - n*ln2_hi cancels exactly (Sterbenz),
			// so r keeps the full precision of x.
			const double r = (x - n * k_ln2_hi) - n * k_ln2_lo;
			return d_ldexp(d_exp_poly(r), static_cast<int>(n));
		}

		inline constexpr double d_exp2(double x) noexcept
		{
			if (d_isnan(x))
				return x;
			if (x >= 1024.0)
				return k_inf;
			if (x <= -1075.0)
				return 0.0;

			const double n = d_rint(x);
			const double f = x - n; // exact, |f| <= 0.5
			const double r = f * k_ln2_hi + f * k_ln2_lo;
			return d_ldexp(d_exp_poly(r), static_cast<int>(n));
		}

		inline constexpr double d_expm1(double x) noexcept
		{
			if (d_isnan(x))
				return x;
			if (!(x < 7.09782712893383973096e+02))
				return k_inf;
			if (x < -7.45133219101941108420e+02)
				return -1.0;

			if (d_abs(x) <= 0.5)
			{
				// Same series as exp, factored by x so nothing cancels.
				double p = 1.0 / 20922789888000.0; // 1/16!
				p = p * x + 1.0 / 1307674368000.0; // 1/15!
				p = p * x + 1.0 / 87178291200.0;   // 1/14!
				p = p * x + 1.0 / 6227020800.0;   // 1/13!
				p = p * x + 1.0 / 479001600.0;    // 1/12!
				p = p * x + 1.0 / 39916800.0;     // 1/11!
				p = p * x + 1.0 / 3628800.0;      // 1/10!
				p = p * x + 1.0 / 362880.0;       // 1/9!
				p = p * x + 1.0 / 40320.0;        // 1/8!
				p = p * x + 1.0 / 5040.0;         // 1/7!
				p = p * x + 1.0 / 720.0;          // 1/6!
				p = p * x + 1.0 / 120.0;          // 1/5!
				p = p * x + 1.0 / 24.0;           // 1/4!
				p = p * x + 1.0 / 6.0;            // 1/3!
				p = p * x + 0.5;                  // 1/2!
				p = p * x + 1.0;                  // 1/1!
				return x * p;
			}
			if (d_abs(x) <= 1.0)
			{
				// expm1(2u) = 2u + u*u with u = expm1(x/2). Writing it as a sum
				// keeps u intact: (2+u) would round away its low bits.
				const double u = d_expm1(0.5 * x);
				return 2.0 * u + u * u;
			}
			return d_exp(x) - 1.0;
		}

		// -----------------------------------------------------------------
		// Logarithms. The mantissa is brought into [sqrt(1/2), sqrt(2)] and
		// log(m) = 2*atanh((m-1)/(m+1)) is evaluated with |q| <= 0.1716.
		//
		// 2*atanh(q) = 2q + 2q*q^2*(1/3 + q^2/5 + ...), and the correction is
		// under 1% of 2q. Adding the two with two_sum and keeping the residual
		// of the division in the low word makes (hi, lo) good to about 2^-70,
		// which is what log2 needs before pow multiplies it by y.
		// -----------------------------------------------------------------
		// f/(2+f) as q + ql, for |f| <= 0.42. 2+f is wider than a double when
		// f > 0, so the bit it loses goes into du and is folded back into the
		// residual; without it the quotient is off by a whole ulp.
		inline constexpr void d_ratio_dd(double f, double& q, double& ql) noexcept
		{
			const double u = 2.0 + f;
			const double du = f - (u - 2.0);
			q = f / u;
			double ph, pl;
			d_two_prod(q, u, ph, pl);
			ql = (((f - ph) - pl) - q * du) / u;
		}

		inline constexpr void d_atanh2_dd(double q, double ql, double& hi, double& lo) noexcept
		{
			const double z = q * q;
			double c = 1.0 / 27.0;
			c = c * z + 1.0 / 25.0;
			c = c * z + 1.0 / 23.0;
			c = c * z + 1.0 / 21.0;
			c = c * z + 1.0 / 19.0;
			c = c * z + 1.0 / 17.0;
			c = c * z + 1.0 / 15.0;
			c = c * z + 1.0 / 13.0;
			c = c * z + 1.0 / 11.0;
			c = c * z + 1.0 / 9.0;
			c = c * z + 1.0 / 7.0;
			c = c * z + 1.0 / 5.0;
			c = c * z + 1.0 / 3.0;
			const double corr = 2.0 * q * z * c;
			d_two_sum(2.0 * q, corr, hi, lo);
			lo += 2.0 * ql;
		}

		// log2(x) as an unevaluated sum hi + lo. pow needs the extra word: one
		// double would cost |y| ulp of relative error in the exponent, which is
		// the whole error budget of the result.
		inline constexpr void d_log2_dd(double x, double& hi, double& lo) noexcept
		{
			int e;
			double m = d_frexp(x, &e);
			if (m < k_sqrt_half)
			{
				m *= 2.0;
				--e;
			}

			// s = (m-1)/(m+1) with the residual of the division.
			double q, ql;
			d_ratio_dd(m - 1.0, q, ql);

			double lh, ll;
			d_atanh2_dd(q, ql, lh, ll);

			// log2(m) = log(m)/ln2.
			double p1, p2;
			d_two_prod(lh, k_inv_ln2, p1, p2);
			p2 += ll * k_inv_ln2;

			// log2(x) = e + log2(m).
			double h, l;
			d_two_sum(static_cast<double>(e), p1, h, l);
			hi = h;
			lo = l + p2;
		}

		inline constexpr double d_log(double x) noexcept
		{
			if (d_isnan(x) || x < 0.0)
				return k_nan;
			if (x == 0.0)
				return -k_inf;
			if (d_isinf(x))
				return k_inf;

			double hi, lo;
			d_log2_dd(x, hi, lo);
			double a, b;
			d_two_prod(hi, k_ln2, a, b);
			return a + (b + lo * k_ln2);
		}

		inline constexpr double d_log2(double x) noexcept
		{
			if (d_isnan(x) || x < 0.0)
				return k_nan;
			if (x == 0.0)
				return -k_inf;
			if (d_isinf(x))
				return k_inf;

			double hi, lo;
			d_log2_dd(x, hi, lo);
			return hi + lo;
		}

		inline constexpr double d_log10(double x) noexcept
		{
			if (d_isnan(x) || x < 0.0)
				return k_nan;
			if (x == 0.0)
				return -k_inf;
			if (d_isinf(x))
				return k_inf;

			double hi, lo;
			d_log2_dd(x, hi, lo);
			double a, b;
			d_two_prod(hi, k_log10_2, a, b);
			return a + (b + lo * k_log10_2);
		}

		inline constexpr double d_log1p(double x) noexcept
		{
			if (d_isnan(x) || x < -1.0)
				return k_nan;
			if (x == -1.0)
				return -k_inf;
			if (d_isinf(x))
				return k_inf;

			if (d_abs(x) <= 0.4)
			{
				// log(1+x) = 2*atanh(x/(2+x)); |x| <= 0.4 keeps the series
				// argument below 0.18 where it converges to full precision.
				double q, ql;
				d_ratio_dd(x, q, ql);

				double hi, lo;
				d_atanh2_dd(q, ql, hi, lo);
				return hi + lo;
			}
			return d_log(1.0 + x);
		}

		// -----------------------------------------------------------------
		// pow, cbrt, hypot.
		// -----------------------------------------------------------------
		inline constexpr bool d_is_integer(double x) noexcept
		{
			return d_abs(x) < 9007199254740992.0 && d_round(x) == x;
		}

		inline constexpr bool d_is_odd_integer(double x) noexcept
		{
			return d_abs(x) < 9007199254740992.0 && d_round(x) == x && d_fmod(x, 2.0) != 0.0;
		}

		inline constexpr double d_pow(double x, double y) noexcept
		{
			if (y == 0.0)
				return 1.0;
			if (x == 1.0)
				return 1.0;
			if (d_isnan(x) || d_isnan(y))
				return k_nan;
			if (y == 1.0)
				return x;

			if (x == 0.0)
			{
				const bool neg = d_signbit(x) && d_is_odd_integer(y);
				if (y > 0.0)
					return neg ? -0.0 : 0.0;
				return neg ? -k_inf : k_inf;
			}

			if (d_isinf(y))
			{
				const double ax = d_abs(x);
				if (ax == 1.0)
					return 1.0;
				return ((ax > 1.0) == (y > 0.0)) ? k_inf : 0.0;
			}

			if (d_isinf(x))
			{
				if (!d_signbit(x) || !d_is_odd_integer(y))
					return (y > 0.0) ? k_inf : 0.0;
				return (y > 0.0) ? -k_inf : -0.0;
			}

			bool negative = false;
			double base = x;
			if (x < 0.0)
			{
				if (!d_is_integer(y))
					return k_nan;
				negative = d_is_odd_integer(y);
				base = -x;
			}

			// y*log2(x) as an exact product, then exp2 of each half: the final
			// multiply carries only the rounding of the two factors.
			double lh, ll;
			d_log2_dd(base, lh, ll);

			double wh, wl;
			d_two_prod(y, lh, wh, wl);

			double w0, w1;
			d_two_sum(wh, wl + y * ll, w0, w1);

			const double r = d_exp2(w0) * d_exp2(w1);
			return negative ? -r : r;
		}
		inline constexpr double d_cbrt(double x) noexcept
		{
			if (x == 0.0 || d_isnan(x) || d_isinf(x))
				return x;

			const double ax = d_abs(x);
			double y = d_exp(d_log(ax) * (1.0 / 3.0));
			// Newton step written without y^3 so it cannot overflow
			y = (2.0 * y + ax / (y * y)) * (1.0 / 3.0);
			return d_signbit(x) ? -y : y;
		}

		inline constexpr double d_hypot(double x, double y) noexcept
		{
			if (d_isinf(x) || d_isinf(y))
				return k_inf;
			if (d_isnan(x) || d_isnan(y))
				return k_nan;

			const double ax = d_abs(x);
			const double ay = d_abs(y);
			const double m = (ax > ay) ? ax : ay;
			const double n = (ax > ay) ? ay : ax;
			if (m == 0.0)
				return 0.0;

			const double r = n / m;
			return m * d_sqrt(1.0 + r * r);
		}

		// -----------------------------------------------------------------
		// Overload plumbing: <cmath> style promotion, integral arguments are
		// evaluated and returned as double, floating point types keep theirs.
		// -----------------------------------------------------------------
		template <typename T>
		inline constexpr bool arithmetic_v = std::is_arithmetic_v<T>;

		template <typename... Ts>
		inline constexpr bool arithmetic_all_v = (std::is_arithmetic_v<Ts> && ...);

		template <typename... Ts>
		using result_t = std::conditional_t<std::is_floating_point_v<std::common_type_t<Ts...>>,
			std::common_type_t<Ts...>, double>;
	}

	// ---------------------------------------------------------------------
	// Square roots.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> sqrt(T x) noexcept
	{
		if constexpr (std::is_same_v<T, float>)
			return detail::f_sqrt(x);
		else
			return static_cast<detail::result_t<T>>(detail::d_sqrt(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> rsqrt(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_rsqrt(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> invsqrt(T x) noexcept
	{
		return rsqrt(x);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> cbrt(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_cbrt(static_cast<double>(x)));
	}

	// ---------------------------------------------------------------------
	// Sign, absolute value, ordering.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr T abs(T x) noexcept
	{
		if constexpr (std::is_integral_v<T>)
		{
			using U = std::make_unsigned_t<T>;
			return (x < T(0)) ? static_cast<T>(U(0) - static_cast<U>(x)) : x;
		}
		else if constexpr (sizeof(T) == 4)
		{
			return std::bit_cast<T>(std::bit_cast<uint32_t>(x) & 0x7fffffffu);
		}
		else
		{
			static_assert(sizeof(T) == 8, "unsupported floating point width");
			return std::bit_cast<T>(std::bit_cast<uint64_t>(x) & 0x7fffffffffffffffull);
		}
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> fabs(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_abs(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> sign(T x) noexcept
	{
		const double v = static_cast<double>(x);
		return static_cast<detail::result_t<T>>(static_cast<double>((v > 0.0) - (v < 0.0)));
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> copysign(A x, B y) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_copysign(static_cast<double>(x), static_cast<double>(y)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr T min(T a, T b) noexcept
	{
		return (b < a) ? b : a;
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr T max(T a, T b) noexcept
	{
		return (a < b) ? b : a;
	}

	// NaN propagates (both comparisons are false), same as the old helper.
	template <typename T, typename L, typename H,
		std::enable_if_t<detail::arithmetic_all_v<T, L, H>, int> = 0>
	inline constexpr detail::result_t<T, L, H> clamp(T value, L low, H high) noexcept
	{
		using R = detail::result_t<T, L, H>;
		const R v = static_cast<R>(value);
		const R lo = static_cast<R>(low);
		const R hi = static_cast<R>(high);
		return (v < lo) ? lo : (v > hi) ? hi : v;
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> saturate(T x) noexcept
	{
		using R = detail::result_t<T>;
		const R v = static_cast<R>(x);
		return (v < R(0)) ? R(0) : (v > R(1)) ? R(1) : v;
	}

	// ---------------------------------------------------------------------
	// Rounding.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> floor(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_floor(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> ceil(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_ceil(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> trunc(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_trunc(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> round(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_round(static_cast<double>(x)));
	}

	// Round half to even, honours the current floating point mode.
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> rint(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_rint(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> nearbyint(T x) noexcept
	{
		return rint(x);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> fract(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_fract(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr long lround(T x) noexcept
	{
		return static_cast<long>(detail::d_round(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr long long llround(T x) noexcept
	{
		return static_cast<long long>(detail::d_round(static_cast<double>(x)));
	}

	// ---------------------------------------------------------------------
	// Remainders.
	// ---------------------------------------------------------------------
	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> fmod(A x, B y) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_fmod(static_cast<double>(x), static_cast<double>(y)));
	}

	// Euclidean style remainder, the sign follows the divisor.
	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> mod(A x, B y) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_mod(static_cast<double>(x), static_cast<double>(y)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> remainder(T x, T y) noexcept
	{
		return fmod(x, y);
	}

	// ---------------------------------------------------------------------
	// Exponent manipulation.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> ldexp(T x, int exponent) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_ldexp(static_cast<double>(x), exponent));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> scalbn(T x, int exponent) noexcept
	{
		return ldexp(x, exponent);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> frexp(T x, int* exponent) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_frexp(static_cast<double>(x), exponent));
	}

	template <typename T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
	inline constexpr T modf(T x, T* integral) noexcept
	{
		if (!detail::d_isfinite(static_cast<double>(x)))
		{
			if (integral) *integral = x;
			return static_cast<T>(detail::d_copysign(0.0, static_cast<double>(x)));
		}
		const double t = detail::d_trunc(static_cast<double>(x));
		if (integral) *integral = static_cast<T>(t);
		return static_cast<T>(static_cast<double>(x) - t);
	}

	// ---------------------------------------------------------------------
	// Exponential and logarithmic functions.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> exp(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_exp(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> exp2(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_exp2(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> expm1(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_expm1(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> log(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_log(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> log2(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_log2(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> log10(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_log10(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> log1p(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_log1p(static_cast<double>(x)));
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> pow(A x, B y) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_pow(static_cast<double>(x), static_cast<double>(y)));
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> hypot(A x, B y) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_hypot(static_cast<double>(x), static_cast<double>(y)));
	}

	// ---------------------------------------------------------------------
	// Trigonometry.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> sin(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_sin(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> cos(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_cos(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> tan(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_tan(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> asin(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_asin(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> acos(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_acos(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> atan(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_atan(static_cast<double>(x)));
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> atan2(A y, B x) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_atan2(static_cast<double>(y), static_cast<double>(x)));
	}

	// sin and cos of the same argument share the argument reduction.
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr void sincos(T x, detail::result_t<T>* s, detail::result_t<T>* c) noexcept
	{
		using R = detail::result_t<T>;
		double ds, dc;
		detail::d_sincos(static_cast<double>(x), ds, dc);
		if (s) *s = static_cast<R>(ds);
		if (c) *c = static_cast<R>(dc);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> deg2rad(T degrees) noexcept
	{
		return static_cast<detail::result_t<T>>(static_cast<double>(degrees) * detail::k_deg_to_rad);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> rad2deg(T radians) noexcept
	{
		return static_cast<detail::result_t<T>>(static_cast<double>(radians) * detail::k_rad_to_deg);
	}

	// Degree variants: the argument is converted once in double precision, the
	// radian kernel does the work and the inverse variants convert back.
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degsin(T degrees) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_sin(static_cast<double>(degrees) * detail::k_deg_to_rad));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degcos(T degrees) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_cos(static_cast<double>(degrees) * detail::k_deg_to_rad));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degtan(T degrees) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_tan(static_cast<double>(degrees) * detail::k_deg_to_rad));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr void degsincos(T degrees, detail::result_t<T>* s, detail::result_t<T>* c) noexcept
	{
		using R = detail::result_t<T>;
		double ds, dc;
		detail::d_sincos(static_cast<double>(degrees) * detail::k_deg_to_rad, ds, dc);
		if (s) *s = static_cast<R>(ds);
		if (c) *c = static_cast<R>(dc);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degasin(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_asin(static_cast<double>(x)) * detail::k_rad_to_deg);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degacos(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_acos(static_cast<double>(x)) * detail::k_rad_to_deg);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> degatan(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_atan(static_cast<double>(x)) * detail::k_rad_to_deg);
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> degatan2(A y, B x) noexcept
	{
		return static_cast<detail::result_t<A, B>>(detail::d_atan2(static_cast<double>(y), static_cast<double>(x)) * detail::k_rad_to_deg);
	}

	// ---------------------------------------------------------------------
	// Hyperbolic functions.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> sinh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_sinh(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> cosh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_cosh(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> tanh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_tanh(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> asinh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_asinh(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> acosh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_acosh(static_cast<double>(x)));
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr detail::result_t<T> atanh(T x) noexcept
	{
		return static_cast<detail::result_t<T>>(detail::d_atanh(static_cast<double>(x)));
	}

	// ---------------------------------------------------------------------
	// Interpolation and classification helpers.
	// ---------------------------------------------------------------------
	template <typename T, typename U, typename V,
		std::enable_if_t<detail::arithmetic_all_v<T, U, V>, int> = 0>
	inline constexpr detail::result_t<T, U, V> lerp(T a, U b, V t) noexcept
	{
		using R = detail::result_t<T, U, V>;
		const R ra = static_cast<R>(a);
		const R rb = static_cast<R>(b);
		return ra + (rb - ra) * static_cast<R>(t);
	}

	template <typename T, typename U, typename V,
		std::enable_if_t<detail::arithmetic_all_v<T, U, V>, int> = 0>
	inline constexpr detail::result_t<T, U, V> inv_lerp(T a, U b, V value) noexcept
	{
		using R = detail::result_t<T, U, V>;
		const R ra = static_cast<R>(a);
		return (static_cast<R>(value) - ra) / (static_cast<R>(b) - ra);
	}

	template <typename T, typename U, typename V, typename W, typename X,
		std::enable_if_t<detail::arithmetic_all_v<T, U, V, W, X>, int> = 0>
	inline constexpr detail::result_t<T, U, V, W, X> remap(T in_low, U in_high, V out_low, W out_high, X value) noexcept
	{
		using R = detail::result_t<T, U, V, W, X>;
		return static_cast<R>(out_low) + (static_cast<R>(value) - static_cast<R>(in_low))
			* (static_cast<R>(out_high) - static_cast<R>(out_low))
			/ (static_cast<R>(in_high) - static_cast<R>(in_low));
	}

	template <typename A, typename B, std::enable_if_t<detail::arithmetic_all_v<A, B>, int> = 0>
	inline constexpr detail::result_t<A, B> step(A edge, B x) noexcept
	{
		return static_cast<detail::result_t<A, B>>(static_cast<detail::result_t<A, B>>(x) < static_cast<detail::result_t<A, B>>(edge) ? 0 : 1);
	}

	template <typename T, typename U, typename V,
		std::enable_if_t<detail::arithmetic_all_v<T, U, V>, int> = 0>
	inline constexpr detail::result_t<T, U, V> smoothstep(T edge0, U edge1, V x) noexcept
	{
		using R = detail::result_t<T, U, V>;
		const R t = clamp((static_cast<R>(x) - static_cast<R>(edge0)) / (static_cast<R>(edge1) - static_cast<R>(edge0)),
			static_cast<R>(0), static_cast<R>(1));
		return t * t * (static_cast<R>(3) - static_cast<R>(2) * t);
	}

	template <typename T, typename U, typename V,
		std::enable_if_t<detail::arithmetic_all_v<T, U, V>, int> = 0>
	inline constexpr detail::result_t<T, U, V> smootherstep(T edge0, U edge1, V x) noexcept
	{
		using R = detail::result_t<T, U, V>;
		const R t = clamp((static_cast<R>(x) - static_cast<R>(edge0)) / (static_cast<R>(edge1) - static_cast<R>(edge0)),
			static_cast<R>(0), static_cast<R>(1));
		return t * t * t * (t * (t * static_cast<R>(6) - static_cast<R>(15)) + static_cast<R>(10));
	}

	// ---------------------------------------------------------------------
	// Classification.
	// ---------------------------------------------------------------------
	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr bool isnan(T x) noexcept
	{
		if constexpr (std::is_floating_point_v<T>)
			return x != x;
		else
			return false;
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr bool isinf(T x) noexcept
	{
		if constexpr (std::is_floating_point_v<T>)
			return detail::d_isinf(static_cast<double>(x));
		else
			return false;
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr bool isfinite(T x) noexcept
	{
		return !isnan(x) && !isinf(x);
	}

	template <typename A, typename B, typename C,
		std::enable_if_t<detail::arithmetic_all_v<A, B, C>, int> = 0>
	inline constexpr bool is_near(A a, B b, C tolerance) noexcept
	{
		using R = detail::result_t<A, B, C>;
		return abs(static_cast<R>(a) - static_cast<R>(b)) <= static_cast<R>(tolerance);
	}

	template <typename T, std::enable_if_t<detail::arithmetic_v<T>, int> = 0>
	inline constexpr bool is_near(T a, T b) noexcept
	{
		return is_near(a, b, epsilon<T>);
	}

	// ---------------------------------------------------------------------
	// Compile time self check. Every translation unit that includes the header
	// evaluates these, which is what keeps the constant evaluated path honest.
	// ---------------------------------------------------------------------
	static_assert(detail::d_sqrt(1.0) == 1.0, "fastmath: constant sqrt is off");
	static_assert(detail::d_sqrt(2.25) == 1.5, "fastmath: constant sqrt is off");
	static_assert(detail::d_sqrt(1.7976931348623157e308) == 1.3407807929942596e154, "fastmath: constant sqrt lost the last bit");
	static_assert(detail::d_isnan(detail::d_sqrt(-2.0)), "fastmath: sqrt of a negative is not NaN");
	static_assert(detail::d_exp(0.0) == 1.0, "fastmath: constant exp is off");
	static_assert(detail::d_log(1.0) == 0.0, "fastmath: constant log is off");
	static_assert(detail::d_pow(2.0, 10.0) == 1024.0, "fastmath: constant pow is off");
	static_assert(detail::d_sin(0.0) == 0.0 && detail::d_cos(0.0) == 1.0, "fastmath: constant trig is off");
	static_assert(degcos(0.0) == 1.0 && degsin(90.0) == 1.0, "fastmath: constant degree trig is off");
}

