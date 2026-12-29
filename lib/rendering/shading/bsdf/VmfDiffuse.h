// SPDX-License-Identifier: Apache-2.0

#pragma once

// Diffuse reflection from a porous surface, from smooth plaster to loose dust.
// Eugene d'Eon and Andrea Weidlich, VMF Diffuse: A unified rough diffuse BRDF
// (EGSR 2024), https://doi.org/10.1111/cgf.15149. Independent implementation of
// the published fits for the first three bounces. Their fit for the remaining
// bounces gains and loses up to a tenth of the light, so it is replaced by a
// reciprocal term that carries exactly what the first three leave over. Its
// color was fitted to random walks through the same surface.

#ifdef ISPC
#define VMF_UNIFORM uniform
#define VMF_TABLE static const uniform
#define VMF_REF
#elif defined(__METAL_VERSION__)
#define VMF_UNIFORM
#define VMF_TABLE constant
#define VMF_REF thread
namespace moonray {
namespace shading {
using namespace metal;
#else
#define VMF_UNIFORM
#define VMF_TABLE static const
#define VMF_REF
#define VMF_STD
#include <algorithm>
#include <cmath>
namespace moonray {
namespace shading {
#endif

// Rows are sqrt(roughness) = i / 16. Mean facing of the microsurface, average
// energy of the first three bounces, and the color of the remaining bounces.
VMF_TABLE float vmfRows[17][6] = {
    {1.00000f, 1.00000f, 0.00000f, 0.00000f, 0.0000f, 0.0000f},
    {0.99792f, 0.99651f, 0.00155f, 0.00000f, 0.0000f, 0.0000f},
    {0.99108f, 0.98670f, 0.00684f, 0.00007f, 0.0000f, 0.0001f},
    {0.97844f, 0.97212f, 0.01753f, 0.00048f, 0.0000f, 0.0634f},
    {0.95862f, 0.95334f, 0.03533f, 0.00194f, 0.0000f, 0.0555f},
    {0.92980f, 0.92897f, 0.06055f, 0.00570f, 0.0000f, 0.1260f},
    {0.88955f, 0.89615f, 0.09061f, 0.01348f, 0.0002f, 0.2005f},
    {0.83449f, 0.85195f, 0.11993f, 0.02693f, 0.0007f, 0.3504f},
    {0.76026f, 0.79409f, 0.14230f, 0.04630f, 0.0009f, 0.5355f},
    {0.66406f, 0.72243f, 0.15459f, 0.06914f, 0.0042f, 0.8847f},
    {0.55077f, 0.64242f, 0.15777f, 0.08978f, 0.0101f, 1.4274f},
    {0.43324f, 0.56420f, 0.15445f, 0.10191f, 0.0278f, 2.2077f},
    {0.32418f, 0.49600f, 0.14678f, 0.10441f, 0.0783f, 3.2889f},
    {0.23020f, 0.44060f, 0.13611f, 0.10060f, 0.1867f, 4.6654f},
    {0.15202f, 0.39656f, 0.12330f, 0.09403f, 0.4324f, 6.2128f},
    {0.08633f, 0.35999f, 0.10895f, 0.08683f, 1.0031f, 7.4130f},
    {0.00000f, 0.30374f, 0.09344f, 0.07996f, 3.6379f, 5.1645f},
};

// Rows as above, columns are sqrt(cosine) = j / 16. Projected area seen from
// behind, then the energy of the first, second and third bounce.
VMF_TABLE float vmfTable[17 * 17][4] = {
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f}, {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.00000f, 1.00000f, 0.00000f, 0.00000f},
    {0.01819f, 0.99834f, 0.00181f, 0.00001f}, {0.01631f, 0.99801f, 0.00181f, 0.00001f},
    {0.01145f, 0.99761f, 0.00179f, 0.00001f}, {0.00578f, 0.99740f, 0.00177f, 0.00001f},
    {0.00179f, 0.99733f, 0.00175f, 0.00001f}, {0.00026f, 0.99731f, 0.00172f, 0.00000f},
    {0.00001f, 0.99730f, 0.00168f, 0.00000f}, {0.00000f, 0.99728f, 0.00165f, 0.00000f},
    {0.00000f, 0.99724f, 0.00162f, 0.00000f}, {0.00000f, 0.99719f, 0.00160f, 0.00000f},
    {0.00000f, 0.99711f, 0.00157f, 0.00000f}, {0.00000f, 0.99699f, 0.00156f, 0.00000f},
    {0.00000f, 0.99684f, 0.00154f, 0.00000f}, {0.00000f, 0.99664f, 0.00153f, 0.00000f},
    {0.00000f, 0.99638f, 0.00153f, 0.00000f}, {0.00000f, 0.99605f, 0.00153f, 0.00000f},
    {0.00000f, 0.99565f, 0.00154f, 0.00000f},
    {0.03754f, 0.99293f, 0.00776f, 0.00009f}, {0.03563f, 0.99205f, 0.00774f, 0.00009f},
    {0.03030f, 0.99077f, 0.00769f, 0.00009f}, {0.02266f, 0.98978f, 0.00762f, 0.00009f},
    {0.01440f, 0.98918f, 0.00753f, 0.00009f}, {0.00739f, 0.98891f, 0.00742f, 0.00009f},
    {0.00284f, 0.98882f, 0.00731f, 0.00009f}, {0.00074f, 0.98880f, 0.00720f, 0.00009f},
    {0.00011f, 0.98878f, 0.00710f, 0.00009f}, {0.00001f, 0.98869f, 0.00701f, 0.00008f},
    {0.00000f, 0.98852f, 0.00693f, 0.00008f}, {0.00000f, 0.98823f, 0.00687f, 0.00008f},
    {0.00000f, 0.98779f, 0.00682f, 0.00007f}, {0.00000f, 0.98718f, 0.00678f, 0.00007f},
    {0.00000f, 0.98635f, 0.00677f, 0.00006f}, {0.00000f, 0.98528f, 0.00677f, 0.00005f},
    {0.00000f, 0.98391f, 0.00679f, 0.00005f},
    {0.05809f, 0.98283f, 0.01917f, 0.00050f}, {0.05620f, 0.98131f, 0.01913f, 0.00051f},
    {0.05077f, 0.97890f, 0.01904f, 0.00051f}, {0.04250f, 0.97680f, 0.01891f, 0.00051f},
    {0.03254f, 0.97533f, 0.01875f, 0.00052f}, {0.02234f, 0.97450f, 0.01857f, 0.00053f},
    {0.01337f, 0.97419f, 0.01838f, 0.00053f}, {0.00671f, 0.97420f, 0.01819f, 0.00054f},
    {0.00268f, 0.97436f, 0.01802f, 0.00054f}, {0.00080f, 0.97452f, 0.01785f, 0.00053f},
    {0.00016f, 0.97456f, 0.01771f, 0.00053f}, {0.00002f, 0.97440f, 0.01759f, 0.00052f},
    {0.00000f, 0.97395f, 0.01750f, 0.00051f}, {0.00000f, 0.97314f, 0.01743f, 0.00049f},
    {0.00000f, 0.97190f, 0.01739f, 0.00047f}, {0.00000f, 0.97012f, 0.01737f, 0.00044f},
    {0.00000f, 0.96773f, 0.01737f, 0.00041f},
    {0.07987f, 0.96676f, 0.03747f, 0.00173f}, {0.07801f, 0.96455f, 0.03742f, 0.00174f},
    {0.07260f, 0.96088f, 0.03730f, 0.00176f}, {0.06414f, 0.95749f, 0.03713f, 0.00180f},
    {0.05343f, 0.95495f, 0.03694f, 0.00184f}, {0.04156f, 0.95339f, 0.03674f, 0.00189f},
    {0.02976f, 0.95275f, 0.03653f, 0.00194f}, {0.01927f, 0.95281f, 0.03632f, 0.00198f},
    {0.01100f, 0.95335f, 0.03612f, 0.00201f}, {0.00535f, 0.95410f, 0.03592f, 0.00204f},
    {0.00212f, 0.95484f, 0.03574f, 0.00205f}, {0.00064f, 0.95535f, 0.03556f, 0.00204f},
    {0.00013f, 0.95547f, 0.03540f, 0.00202f}, {0.00001f, 0.95503f, 0.03526f, 0.00199f},
    {0.00000f, 0.95389f, 0.03512f, 0.00194f}, {0.00000f, 0.95188f, 0.03500f, 0.00187f},
    {0.00000f, 0.94883f, 0.03488f, 0.00178f},
    {0.10285f, 0.94331f, 0.06305f, 0.00457f}, {0.10104f, 0.94036f, 0.06298f, 0.00460f},
    {0.09574f, 0.93532f, 0.06286f, 0.00469f}, {0.08731f, 0.93051f, 0.06272f, 0.00482f},
    {0.07634f, 0.92676f, 0.06258f, 0.00499f}, {0.06365f, 0.92435f, 0.06245f, 0.00517f},
    {0.05021f, 0.92329f, 0.06231f, 0.00535f}, {0.03708f, 0.92339f, 0.06215f, 0.00552f},
    {0.02530f, 0.92439f, 0.06198f, 0.00567f}, {0.01565f, 0.92596f, 0.06178f, 0.00579f},
    {0.00856f, 0.92776f, 0.06155f, 0.00587f}, {0.00400f, 0.92946f, 0.06129f, 0.00591f},
    {0.00152f, 0.93074f, 0.06098f, 0.00590f}, {0.00043f, 0.93131f, 0.06062f, 0.00585f},
    {0.00007f, 0.93091f, 0.06022f, 0.00574f}, {0.00000f, 0.92925f, 0.05978f, 0.00559f},
    {0.00000f, 0.92606f, 0.05928f, 0.00539f},
    {0.12688f, 0.91134f, 0.09427f, 0.01014f}, {0.12515f, 0.90760f, 0.09418f, 0.01022f},
    {0.12005f, 0.90109f, 0.09406f, 0.01045f}, {0.11184f, 0.89472f, 0.09398f, 0.01080f},
    {0.10096f, 0.88958f, 0.09394f, 0.01124f}, {0.08802f, 0.88612f, 0.09391f, 0.01173f},
    {0.07376f, 0.88444f, 0.09388f, 0.01223f}, {0.05905f, 0.88441f, 0.09380f, 0.01271f},
    {0.04479f, 0.88575f, 0.09364f, 0.01313f}, {0.03184f, 0.88810f, 0.09338f, 0.01348f},
    {0.02091f, 0.89104f, 0.09300f, 0.01374f}, {0.01242f, 0.89412f, 0.09248f, 0.01389f},
    {0.00648f, 0.89691f, 0.09180f, 0.01393f}, {0.00283f, 0.89894f, 0.09097f, 0.01385f},
    {0.00095f, 0.89979f, 0.08997f, 0.01365f}, {0.00019f, 0.89904f, 0.08879f, 0.01333f},
    {0.00000f, 0.89627f, 0.08745f, 0.01289f},
    {0.15162f, 0.87058f, 0.12760f, 0.01943f}, {0.15000f, 0.86600f, 0.12746f, 0.01960f},
    {0.14519f, 0.85789f, 0.12727f, 0.02011f}, {0.13738f, 0.84974f, 0.12714f, 0.02087f},
    {0.12691f, 0.84293f, 0.12707f, 0.02183f}, {0.11420f, 0.83808f, 0.12702f, 0.02290f},
    {0.09982f, 0.83539f, 0.12692f, 0.02400f}, {0.08442f, 0.83481f, 0.12672f, 0.02504f},
    {0.06874f, 0.83607f, 0.12635f, 0.02598f}, {0.05352f, 0.83882f, 0.12577f, 0.02676f},
    {0.03950f, 0.84258f, 0.12493f, 0.02735f}, {0.02729f, 0.84684f, 0.12381f, 0.02771f},
    {0.01734f, 0.85107f, 0.12238f, 0.02783f}, {0.00986f, 0.85468f, 0.12063f, 0.02771f},
    {0.00478f, 0.85709f, 0.11855f, 0.02733f}, {0.00176f, 0.85772f, 0.11614f, 0.02670f},
    {0.00029f, 0.85599f, 0.11339f, 0.02582f},
    {0.17620f, 0.82188f, 0.15883f, 0.03243f}, {0.17472f, 0.81642f, 0.15857f, 0.03274f},
    {0.17032f, 0.80654f, 0.15812f, 0.03364f}, {0.16313f, 0.79634f, 0.15768f, 0.03504f},
    {0.15339f, 0.78746f, 0.15724f, 0.03678f}, {0.14141f, 0.78071f, 0.15676f, 0.03872f},
    {0.12757f, 0.77640f, 0.15617f, 0.04072f}, {0.11236f, 0.77454f, 0.15538f, 0.04263f},
    {0.09632f, 0.77496f, 0.15433f, 0.04436f}, {0.08003f, 0.77730f, 0.15295f, 0.04580f},
    {0.06412f, 0.78112f, 0.15118f, 0.04690f}, {0.04916f, 0.78591f, 0.14899f, 0.04760f},
    {0.03571f, 0.79106f, 0.14635f, 0.04788f}, {0.02421f, 0.79596f, 0.14324f, 0.04771f},
    {0.01495f, 0.79994f, 0.13964f, 0.04708f}, {0.00804f, 0.80231f, 0.13555f, 0.04601f},
    {0.00338f, 0.80235f, 0.13096f, 0.04448f},
    {0.19885f, 0.76748f, 0.18445f, 0.04723f}, {0.19755f, 0.76112f, 0.18399f, 0.04769f},
    {0.19370f, 0.74936f, 0.18308f, 0.04905f}, {0.18738f, 0.73688f, 0.18199f, 0.05115f},
    {0.17873f, 0.72555f, 0.18077f, 0.05379f}, {0.16797f, 0.71635f, 0.17939f, 0.05675f},
    {0.15536f, 0.70970f, 0.17780f, 0.05981f}, {0.14123f, 0.70572f, 0.17593f, 0.06277f},
    {0.12594f, 0.70428f, 0.17371f, 0.06545f}, {0.10991f, 0.70513f, 0.17107f, 0.06774f},
    {0.09359f, 0.70788f, 0.16797f, 0.06952f}, {0.07746f, 0.71208f, 0.16436f, 0.07072f},
    {0.06197f, 0.71717f, 0.16021f, 0.07130f}, {0.04757f, 0.72257f, 0.15550f, 0.07124f},
    {0.03466f, 0.72763f, 0.15022f, 0.07051f}, {0.02356f, 0.73167f, 0.14436f, 0.06912f},
    {0.01448f, 0.73395f, 0.13791f, 0.06707f},
    {0.21749f, 0.71177f, 0.20261f, 0.06072f}, {0.21642f, 0.70456f, 0.20191f, 0.06128f},
    {0.21321f, 0.69101f, 0.20041f, 0.06296f}, {0.20794f, 0.67626f, 0.19847f, 0.06559f},
    {0.20067f, 0.66240f, 0.19621f, 0.06891f}, {0.19156f, 0.65051f, 0.19365f, 0.07266f},
    {0.18075f, 0.64112f, 0.19078f, 0.07655f}, {0.16845f, 0.63442f, 0.18755f, 0.08036f},
    {0.15491f, 0.63037f, 0.18393f, 0.08385f}, {0.14038f, 0.62880f, 0.17985f, 0.08688f},
    {0.12516f, 0.62941f, 0.17530f, 0.08932f}, {0.10956f, 0.63183f, 0.17023f, 0.09107f},
    {0.09392f, 0.63565f, 0.16461f, 0.09209f}, {0.07857f, 0.64038f, 0.15842f, 0.09233f},
    {0.06386f, 0.64549f, 0.15166f, 0.09178f}, {0.05009f, 0.65042f, 0.14430f, 0.09044f},
    {0.03758f, 0.65456f, 0.13635f, 0.08833f},
    {0.23099f, 0.66019f, 0.21315f, 0.07039f}, {0.23015f, 0.65228f, 0.21220f, 0.07096f},
    {0.22762f, 0.63721f, 0.21009f, 0.07272f}, {0.22345f, 0.62050f, 0.20728f, 0.07548f},
    {0.21768f, 0.60438f, 0.20395f, 0.07900f}, {0.21038f, 0.59002f, 0.20019f, 0.08299f},
    {0.20167f, 0.57801f, 0.19602f, 0.08716f}, {0.19165f, 0.56860f, 0.19145f, 0.09124f},
    {0.18045f, 0.56180f, 0.18647f, 0.09502f}, {0.16824f, 0.55749f, 0.18107f, 0.09832f},
    {0.15518f, 0.55546f, 0.17521f, 0.10101f}, {0.14148f, 0.55546f, 0.16888f, 0.10298f},
    {0.12733f, 0.55716f, 0.16205f, 0.10419f}, {0.11296f, 0.56023f, 0.15471f, 0.10459f},
    {0.09858f, 0.56429f, 0.14685f, 0.10418f}, {0.08444f, 0.56894f, 0.13845f, 0.10294f},
    {0.07076f, 0.57375f, 0.12951f, 0.10089f},
    {0.23974f, 0.61633f, 0.21697f, 0.07560f}, {0.23910f, 0.60789f, 0.21581f, 0.07611f},
    {0.23721f, 0.59164f, 0.21316f, 0.07773f}, {0.23407f, 0.57339f, 0.20956f, 0.08031f},
    {0.22972f, 0.55548f, 0.20527f, 0.08360f}, {0.22420f, 0.53914f, 0.20043f, 0.08735f},
    {0.21755f, 0.52498f, 0.19512f, 0.09125f}, {0.20984f, 0.51327f, 0.18938f, 0.09507f},
    {0.20115f, 0.50407f, 0.18325f, 0.09859f}, {0.19155f, 0.49729f, 0.17673f, 0.10163f},
    {0.18115f, 0.49277f, 0.16981f, 0.10406f}, {0.17004f, 0.49033f, 0.16250f, 0.10581f},
    {0.15834f, 0.48973f, 0.15477f, 0.10680f}, {0.14618f, 0.49073f, 0.14661f, 0.10700f},
    {0.13369f, 0.49309f, 0.13802f, 0.10640f}, {0.12101f, 0.49655f, 0.12897f, 0.10499f},
    {0.10827f, 0.50084f, 0.11946f, 0.10279f},
    {0.24494f, 0.58099f, 0.21541f, 0.07724f}, {0.24449f, 0.57215f, 0.21408f, 0.07767f},
    {0.24314f, 0.55502f, 0.21096f, 0.07906f}, {0.24090f, 0.53561f, 0.20670f, 0.08130f},
    {0.23780f, 0.51636f, 0.20161f, 0.08418f}, {0.23383f, 0.49851f, 0.19587f, 0.08744f},
    {0.22905f, 0.48270f, 0.18961f, 0.09083f}, {0.22346f, 0.46922f, 0.18292f, 0.09411f},
    {0.21711f, 0.45813f, 0.17585f, 0.09708f}, {0.21004f, 0.44936f, 0.16844f, 0.09958f},
    {0.20230f, 0.44279f, 0.16071f, 0.10150f}, {0.19393f, 0.43826f, 0.15265f, 0.10274f},
    {0.18501f, 0.43560f, 0.14426f, 0.10326f}, {0.17558f, 0.43462f, 0.13554f, 0.10301f},
    {0.16572f, 0.43514f, 0.12647f, 0.10200f}, {0.15550f, 0.43702f, 0.11704f, 0.10020f},
    {0.14500f, 0.44007f, 0.10723f, 0.09764f},
    {0.24782f, 0.55313f, 0.20974f, 0.07663f}, {0.24752f, 0.54397f, 0.20826f, 0.07697f},
    {0.24663f, 0.52617f, 0.20477f, 0.07813f}, {0.24515f, 0.50587f, 0.19998f, 0.08002f},
    {0.24309f, 0.48558f, 0.19423f, 0.08246f}, {0.24045f, 0.46657f, 0.18776f, 0.08521f},
    {0.23726f, 0.44950f, 0.18073f, 0.08804f}, {0.23351f, 0.43465f, 0.17328f, 0.09074f},
    {0.22922f, 0.42209f, 0.16547f, 0.09311f}, {0.22442f, 0.41177f, 0.15737f, 0.09503f},
    {0.21912f, 0.40357f, 0.14900f, 0.09636f}, {0.21335f, 0.39735f, 0.14037f, 0.09705f},
    {0.20713f, 0.39296f, 0.13151f, 0.09703f}, {0.20049f, 0.39024f, 0.12238f, 0.09627f},
    {0.19346f, 0.38905f, 0.11300f, 0.09477f}, {0.18607f, 0.38928f, 0.10334f, 0.09251f},
    {0.17835f, 0.39080f, 0.09338f, 0.08952f},
    {0.24930f, 0.53063f, 0.20099f, 0.07481f}, {0.24914f, 0.52121f, 0.19939f, 0.07508f},
    {0.24863f, 0.50284f, 0.19561f, 0.07604f}, {0.24779f, 0.48179f, 0.19038f, 0.07763f},
    {0.24661f, 0.46062f, 0.18411f, 0.07968f}, {0.24510f, 0.44062f, 0.17705f, 0.08198f},
    {0.24327f, 0.42247f, 0.16942f, 0.08431f}, {0.24111f, 0.40645f, 0.16135f, 0.08648f},
    {0.23864f, 0.39265f, 0.15295f, 0.08832f}, {0.23585f, 0.38101f, 0.14430f, 0.08970f},
    {0.23276f, 0.37142f, 0.13543f, 0.09051f}, {0.22937f, 0.36374f, 0.12638f, 0.09067f},
    {0.22568f, 0.35783f, 0.11715f, 0.09015f}, {0.22172f, 0.35354f, 0.10774f, 0.08892f},
    {0.21748f, 0.35074f, 0.09814f, 0.08695f}, {0.21298f, 0.34931f, 0.08833f, 0.08425f},
    {0.20823f, 0.34915f, 0.07831f, 0.08083f},
    {0.25001f, 0.49754f, 0.18994f, 0.07246f}, {0.25001f, 0.48783f, 0.18825f, 0.07267f},
    {0.25000f, 0.46876f, 0.18422f, 0.07347f}, {0.25000f, 0.44673f, 0.17865f, 0.07481f},
    {0.25000f, 0.42433f, 0.17195f, 0.07654f}, {0.25000f, 0.40290f, 0.16443f, 0.07846f},
    {0.25000f, 0.38311f, 0.15630f, 0.08039f}, {0.25000f, 0.36527f, 0.14774f, 0.08212f},
    {0.25000f, 0.34947f, 0.13887f, 0.08352f}, {0.25000f, 0.33564f, 0.12978f, 0.08444f},
    {0.25000f, 0.32367f, 0.12052f, 0.08480f}, {0.25000f, 0.31342f, 0.11114f, 0.08453f},
    {0.25000f, 0.30473f, 0.10163f, 0.08358f}, {0.25000f, 0.29744f, 0.09200f, 0.08192f},
    {0.25000f, 0.29140f, 0.08224f, 0.07955f}, {0.25000f, 0.28649f, 0.07234f, 0.07646f},
    {0.25000f, 0.28259f, 0.06228f, 0.07266f},
};

struct VmfDiffuse
{
    float r, row, mean, rest;   // rest is the average energy after three bounces
    float a1, a2, a3;
    float h1, h2;
};

// Values that depend on the cosine of one direction.
struct VmfSide
{
    float u, back, front;       // projected area seen from behind and from the front
    float e1, e2, e3;           // energy of each of the first three bounces
};

// Weight of each bounce for one color channel.
struct VmfColor
{
    float c1, c2, c3, more;
};

static inline float
vmfRow(float row, const VMF_UNIFORM int column)
{
    int i = (int) row;
    i = i > 15 ? 15 : i;
    return vmfRows[i][column] + (vmfRows[i + 1][column] - vmfRows[i][column]) * (row - i);
}

static inline void
vmfInit(VMF_REF VmfDiffuse& d, float roughness)
{
#ifdef VMF_STD
    using std::max;
    using std::min;
    using std::sqrt;
#endif
    d.r = min(max(roughness, 0.f), 1.f);
    d.row = 16.f * sqrt(d.r);
    d.mean = vmfRow(d.row, 0);
    d.a1 = vmfRow(d.row, 1);
    d.a2 = vmfRow(d.row, 2);
    d.a3 = vmfRow(d.row, 3);
    d.rest = max(1.f - d.a1 - d.a2 - d.a3, 0.f);
    d.h1 = vmfRow(d.row, 4);
    d.h2 = vmfRow(d.row, 5);
}

static inline VmfSide
vmfSide(VMF_REF const VmfDiffuse& d, float cosine)
{
#ifdef VMF_STD
    using std::max;
    using std::min;
    using std::sqrt;
#endif
    VmfSide s;
    s.u = min(max(cosine, 1.e-4f), 1.f);
    const float x = 16.f * sqrt(s.u);
    int i = (int) d.row, j = (int) x;
    i = i > 15 ? 15 : i;
    j = j > 15 ? 15 : j;
    const float a = d.row - i, b = x - j;
    const float w00 = (1.f - a) * (1.f - b), w01 = (1.f - a) * b, w10 = a * (1.f - b), w11 = a * b;
    const int k = 17 * i + j;
    s.back = w00*vmfTable[k][0] + w01*vmfTable[k+1][0] + w10*vmfTable[k+17][0] + w11*vmfTable[k+18][0];
    s.e1 = w00*vmfTable[k][1] + w01*vmfTable[k+1][1] + w10*vmfTable[k+17][1] + w11*vmfTable[k+18][1];
    s.e2 = w00*vmfTable[k][2] + w01*vmfTable[k+1][2] + w10*vmfTable[k+17][2] + w11*vmfTable[k+18][2];
    s.e3 = w00*vmfTable[k][3] + w01*vmfTable[k+1][3] + w10*vmfTable[k+17][3] + w11*vmfTable[k+18][3];
    s.front = s.back + s.u * d.mean;
    return s;
}

static inline VmfColor
vmfBounces(VMF_REF const VmfDiffuse& d, float c)
{
#ifdef VMF_STD
    using std::max;
    using std::sqrt;
#endif
    VmfColor k;
    k.c1 = c;
    k.c2 = c * c;
    k.c3 = k.c2 * c;
    const float loss = max(1.f - c, 0.f);
    k.more = k.c2 * k.c2 / (1.f + d.h1 * sqrt(loss) + d.h2 * loss);
    return k;
}

static inline float
vmfAverage(VMF_REF const VmfDiffuse& d, VMF_REF const VmfColor& k)
{
    return k.c1 * d.a1 + k.c2 * d.a2 + k.c3 * d.a3 + k.more * d.rest;
}

// Find the color of the grains that gives the surface the requested color.
static inline VmfColor
vmfColor(VMF_REF const VmfDiffuse& d, float color)
{
#ifdef VMF_STD
    using std::max;
    using std::min;
    using std::sqrt;
#endif
    const float target = min(max(color, 0.f), 1.f);
    // Solve in sqrt(1 - c), where the reflectance is close to a straight line.
    float lo = 0.f, hi = sqrt(1.f - target), flo = 1.f - target;
    // The grains are never darker than the surface, so the root is bracketed.
    float fhi = vmfAverage(d, vmfBounces(d, target)) - target;
    float q = hi;
    for (VMF_UNIFORM int i = 0; i < 6; ++i) {
        const float width = flo - fhi;
        q = width > 1.e-7f ? (lo * -fhi + hi * flo) / width : hi;
        const float f = vmfAverage(d, vmfBounces(d, 1.f - q * q)) - target;
        // Illinois rule: halve the end that did not move.
        if (f > 0.f) {
            lo = q;
            flo = f;
            fhi = fhi * 0.5f;
        } else {
            hi = q;
            fhi = f;
            flo = flo * 0.5f;
        }
    }
    return vmfBounces(d, 1.f - q * q);
}

// Reflectance for one color channel, without the incoming cosine. The tangent
// is the dot product of the two directions projected onto the surface.
struct VmfValue
{
    float f1, f2, f3, more;
};

static inline VmfValue
vmfEval(VMF_REF const VmfDiffuse& d, VMF_REF const VmfSide& o, VMF_REF const VmfSide& i, float tangent)
{
#ifdef VMF_STD
    using std::max;
    using std::pow;
    using std::sqrt;
#endif
    const float r = d.r;
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r4 = r2 * r2;
    const float r25 = r2 * sqrt(r);
    const float p = o.u * i.u, s = o.u + i.u, q = o.u * o.u + i.u * i.u;
    const float t2 = (1.f - o.u * o.u) * (1.f - i.u * i.u);
    const float k = 0.31830988618f;
    const float ks = k / s;
    const float area = o.front * i.front, over = k / (i.u * o.back + o.u * i.front);

    const float c100 = 1.f + (0.84f*r4 - 0.1f*r) / (9.f*r3 + 1.f);
    const float c101 = (-9.47f*r3 + 20.4f*r2 + 0.0173f*r) / (7.46f*r + 1.f);
    const float c102 = (2.37f*r2 - 0.927f*r) / (r2 + 1.24f);
    const float c103 = (-1.54f*r2 - 0.11f*r) / (7.1f*r2 - 1.05f*r + 1.f);
    const float c110 = (0.54f*r - 0.182f*r3) / (1.32f*r2 + 1.f);
    const float c111 = (-0.375f*r3 + 0.62f*r2 - 0.097f*r) / (0.4f*r3 + 1.f);
    const float c112 = -0.681f*r2 + 0.862f*r + 0.283f;
    const float c120 = (5.1f*r2 + 2.25f*r) / (32.4f*r2 + 9.8f*r + 1.f);
    const float c121 = (6.f*r3 - 4.32f*r) / (287.f*r3 + 9.7f*r + 1.f);

    const float c200 = (0.226f*r2 + 0.00056f*r) / (7.07f*r2 + 1.f);
    const float c201 = (-12.04f*r3 + 4.57f*r2 - 0.268f*r) / (36.7f*r3 + 1.f);
    const float c202 = (-0.97f*r3 + 2.52f*r2 + 0.418f*r) / (10.f*r2 + 1.f);
    const float c203 = (2.65f*r3 - 2.25f*r2 + 0.068f*r) / (21.4f*r3 + 1.f);
    const float c204 = (0.05f*r - 4.22f*r3) / (43.1f*r3 + 17.6f*r2 + 1.f);
    const float c210 = (-0.027f*r3 - 0.049f*r) / (3.36f*r2 + 1.f);
    const float c211 = (-8.332f*r25 + 6.073f*r3 + 2.77f*r2) / (50.f*r4 + 1.f);
    const float c212 = (-0.295f*r3 - 0.431f*r2) / (23.9f*r3 + 1.f);

    const float c300 = (0.262f*r4 - 0.083f*r3) / (38.6f*r4 - 1.9f*r2 + 1.f);
    const float c301 = (4.95f*r25 - 2.44f*r3 - 0.627f*r2) / (31.5f*r4 + 1.f);
    const float c302 = (0.31f*r25 + 1.4f*r3 + 0.33f*r2) / (20.f*r3 + 1.f);
    const float c303 = (1.77f*r25 - 4.06f*r3 - 0.74f*r2) / (215.f*r4*r + 1.f);
    const float c304 = -1.026f*r3 / (13.2f*r3 + 5.81f*r2 + 1.f);
    const float c310 = (0.028f*r2 - 0.0132f*r3) / (-3.315f*r4 + 7.46f*r2 + 1.f);
    const float c311 = (0.162f*r25 + 0.302f*r3 - 0.134f*r2) / (57.5f*r4*sqrt(r) + 1.f);
    const float c312 = (0.5f*r25 - 0.207f*r3 - 0.119f*r2) / (18.7f*r3 + 1.f);

    VmfValue v;
    v.f1 = over * (area * (c100 + c101*p + c102*p*p + c103*q) + pow(area, c112) * tangent * (c110 + c111*p)) +
           ks * (2.f*tangent*tangent - t2) * (c120 + c121*o.u) * (c120 + c121*i.u);
    v.f2 = ks * (c200 + c201*p + c202*s + c203*p*p + c204*q + tangent * (c210 + c211*p + c212*s));
    v.f3 = ks * (c300 + c301*p + c302*s + c303*p*p + c304*q + tangent * (c310 + c311*p + c312*s));
    v.f1 = max(v.f1, 0.f);
    v.f2 = max(v.f2, 0.f);
    v.f3 = max(v.f3, 0.f);
    v.more = d.rest > 1.e-6f ? k * max(1.f - o.e1 - o.e2 - o.e3, 0.f) * max(1.f - i.e1 - i.e2 - i.e3, 0.f) / d.rest : 0.f;
    return v;
}

static inline float
vmfTint(VMF_REF const VmfValue& v, VMF_REF const VmfColor& c)
{
    return c.c1 * v.f1 + c.c2 * v.f2 + c.c3 * v.f3 + c.more * v.more;
}

static inline float
vmfReflectance(VMF_REF const VmfSide& o, VMF_REF const VmfColor& c)
{
    return c.c1 * o.e1 + c.c2 * o.e2 + c.c3 * o.e3 + c.more * (1.f - o.e1 - o.e2 - o.e3);
}

// Porous surfaces brighten toward grazing angles, so part of the samples are
// spread evenly over the hemisphere.
static inline float
vmfPdf(VMF_REF const VmfDiffuse& d, float cosine)
{
    const float even = 0.5f * d.r;
    return cosine > 0.f ? 0.31830988618f * ((1.f - even) * cosine + 0.5f * even) : 0.f;
}

static inline void
vmfSample(VMF_REF const VmfDiffuse& d, float u, float v, VMF_REF float& x, VMF_REF float& y, VMF_REF float& z)
{
#ifdef VMF_STD
    using std::cos;
    using std::max;
    using std::min;
    using std::sin;
    using std::sqrt;
#endif
    const float even = 0.5f * d.r;
    if (u < even) {
        z = 1.f - u / even;
    } else {
        z = sqrt(max(1.f - (u - even) / (1.f - even), 0.f));
    }
    z = min(max(z, 1.e-6f), 1.f);
    const float s = sqrt(max(1.f - z * z, 0.f)), phi = 6.28318530718f * v;
    x = s * cos(phi);
    y = s * sin(phi);
}

#undef VMF_UNIFORM
#undef VMF_TABLE
#undef VMF_REF
#undef VMF_STD

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
