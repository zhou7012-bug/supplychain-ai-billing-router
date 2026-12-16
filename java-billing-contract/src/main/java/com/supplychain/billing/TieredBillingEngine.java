package com.supplychain.billing;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.Map;
import java.util.Set;

/**
 * Deterministic 4-tier supply-chain billing engine (Java 17 production authority).
 *
 * Enforces the strict zero-hallucination boundary: Python/LLM only extracts structured
 * parameters and calls this deterministic engine for authoritative monetary computation.
 */
public class TieredBillingEngine {

    public enum BillingTier {
        INTRA_CITY, INTRA_PROVINCE, ECONOMIC_ZONE, CROSS_PROVINCE
    }

    public record RateTemplate(
            String templateId,
            BillingTier tier,
            BigDecimal firstWeightPrice,
            BigDecimal continuousWeightPrice,
            int lightThrowingFactor
    ) {}

    public record BillingResult(
            String templateId,
            BillingTier tier,
            BigDecimal chargeableWeightKg,
            BigDecimal totalAmountCny
    ) {}

    private static final Map<String, String> CITY_PROVINCE = Map.ofEntries(
            Map.entry("北京", "北京市"), Map.entry("天津", "天津市"), Map.entry("石家庄", "河北省"),
            Map.entry("上海", "上海市"), Map.entry("杭州", "浙江省"), Map.entry("南京", "江苏省"),
            Map.entry("苏州", "江苏省"), Map.entry("广州", "广东省"), Map.entry("深圳", "广东省")
    );

    private static final Map<String, Set<String>> ECONOMIC_ZONES = Map.of(
            "江浙沪", Set.of("上海", "杭州", "南京", "苏州"),
            "京津冀", Set.of("北京", "天津", "石家庄")
    );

    public BillingResult compute(
            String senderCity,
            String receiverCity,
            double actualWeightKg,
            double volumeCm3
    ) {
        RateTemplate tpl = matchTemplate(senderCity, receiverCity);
        double volumetricWeight = volumeCm3 > 0 ? volumeCm3 / tpl.lightThrowingFactor() : 0.0;
        double rawChargeable = Math.max(actualWeightKg, volumetricWeight);
        BigDecimal chargeable = roundChargeableWeight(rawChargeable);

        BigDecimal extraWeight = chargeable.subtract(BigDecimal.ONE).max(BigDecimal.ZERO);
        BigDecimal total = tpl.firstWeightPrice()
                .add(extraWeight.multiply(tpl.continuousWeightPrice()))
                .setScale(2, RoundingMode.HALF_UP);

        return new BillingResult(tpl.templateId(), tpl.tier(), chargeable, total);
    }

    public static BigDecimal roundChargeableWeight(double rawKg) {
        if (rawKg <= 1.0) {
            return BigDecimal.ONE;
        }
        if (rawKg <= 10.0) {
            return BigDecimal.valueOf(rawKg).setScale(1, RoundingMode.HALF_UP);
        }
        if (rawKg < 100.0) {
            double steps = Math.ceil(rawKg * 2.0) / 2.0;
            return BigDecimal.valueOf(steps).setScale(1, RoundingMode.HALF_UP);
        }
        return BigDecimal.valueOf(rawKg).setScale(0, RoundingMode.HALF_UP);
    }

    private RateTemplate matchTemplate(String sender, String receiver) {
        if (sender.equals(receiver)) {
            return new RateTemplate("TPL_INTRA_CITY", BillingTier.INTRA_CITY,
                    BigDecimal.valueOf(10.0), BigDecimal.valueOf(2.0), 6000);
        }
        String sp = CITY_PROVINCE.get(sender);
        String rp = CITY_PROVINCE.get(receiver);
        if (sp != null && sp.equals(rp)) {
            return new RateTemplate("TPL_INTRA_PROVINCE", BillingTier.INTRA_PROVINCE,
                    BigDecimal.valueOf(12.0), BigDecimal.valueOf(3.0), 6000);
        }
        for (Map.Entry<String, Set<String>> zone : ECONOMIC_ZONES.entrySet()) {
            if (zone.getValue().contains(sender) && zone.getValue().contains(receiver)) {
                return zone.getKey().equals("江浙沪")
                        ? new RateTemplate("TPL_ZONE_JZH", BillingTier.ECONOMIC_ZONE,
                        BigDecimal.valueOf(13.0), BigDecimal.valueOf(3.5), 6000)
                        : new RateTemplate("TPL_ZONE_JJJ", BillingTier.ECONOMIC_ZONE,
                        BigDecimal.valueOf(14.0), BigDecimal.valueOf(4.0), 6000);
            }
        }
        return new RateTemplate("TPL_CROSS_PROVINCE", BillingTier.CROSS_PROVINCE,
                BigDecimal.valueOf(18.0), BigDecimal.valueOf(6.0), 6000);
    }
}
